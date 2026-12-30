"""Chase mode's performance recorder: a long session written down as it goes, to find its stutters, slowdowns, heat
throttling and memory growth afterwards.

    python -m arhtmodelviewer.perfrec [FOLDER]        what a recording says (without FOLDER: the newest)

Switched on by this PC's own chase page (menu, Display; or /chase?record=1), off otherwise.  One folder a recording,
output/perf/<date-time>/, two files of JSON lines, only ever added to, so a crash or a closed tab loses 2-3 s at most:

- server.jsonl: this process, once a second (``k``: "v"): the model's clock, speed, step and zooms, requests, waits for the
  run's lock, memory, Metal's counters, heat; "start", "power", "end" and the browser's memory ("br") now and then;
- page.jsonl: what the page sends every 2 s (web/js/chase/perfrec.js), each batch after a line "b" with the page's
  clock when it was sent and this one's when it came: the reader puts the page's times on this clock with them.

Times (``t``) are ms since 1970.  Nothing leaves this PC, and no names or chat are in it: the page sends numbers and
fixed words, and clean() keeps only short plain text."""
from __future__ import annotations

import ctypes
import json
import logging
import math
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import PROJECT

log = logging.getLogger(__name__)

ROOT = PROJECT / "output" / "perf"
MAX_MB = 100.0                  # a recording's two files together (a long session writes some 5-15 MB an hour)
PAGE_GONE = 600.0               # s without a word from the page before it ends (a hidden tab is let run once a minute)
PAGE_LEFT = 60.0                # the same once the page said it was closing (a reload is back within seconds)
BROWSER_EVERY, POWER_EVERY = 10.0, 60.0
BATCH_MAX = 512 * 1024
KINDS = {"start", "s", "set", "hid", "vis", "long", "ev", "end"}
_ID = re.compile(r"\d{8}-\d{6}(-\d+)?")
_BAD = re.compile(r"[^A-Za-z0-9 _.,:()/+%-]")


def clean(o, depth: int = 0):
    """What the page may have written: numbers, yes or no, short plain words, and lists and tables of them."""
    if o is None or isinstance(o, (bool, int)):
        return o
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, str):
        return _BAD.sub("", o)[:90]
    if depth < 5 and isinstance(o, list):
        return [clean(v, depth + 1) for v in o[:1200]]
    if depth < 5 and isinstance(o, dict):
        return {_BAD.sub("", str(k))[:40]: clean(v, depth + 1) for k, v in list(o.items())[:60]}
    return None


# ---------------------------------------------------------------- what the system tells (no new package, no root)
class _Rusage(ctypes.Structure):            # macOS <sys/resource.h> rusage_info_v2
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(k, ctypes.c_uint64) for k in (
        "user", "system", "pkg", "intr", "pageins", "wired", "resident", "footprint", "start", "exit",
        "cuser", "csystem", "cpkg", "cintr", "cpageins", "celapsed", "dread", "dwrite")]


class System:
    """Memory and processor time by process, memory pressure and heat.  Whatever cannot be read is left out."""
    BROWSERS = (("chrome", ("Google Chrome", "Chromium")), ("safari", ("com.apple.WebKit", "Safari")),
                ("edge", ("Microsoft Edge",)), ("firefox", ("firefox", "plugin-container")), ("brave", ("Brave",)), ("arc", ("Arc",)))

    def __init__(self):
        self.mac = sys.platform == "darwin"
        self.token = None
        if self.mac:
            self.c = ctypes.CDLL(None)
            base = (ctypes.c_uint32 * 2)()
            self.c.mach_timebase_info(base)
            self.tick = base[0] / max(1, base[1]) / 1e9          # s in one of the kernel's clock ticks
            tok = ctypes.c_int()
            if self.c.notify_register_check(b"com.apple.system.thermalpressurelevel", ctypes.byref(tok)) == 0:
                self.token = tok

    def process(self, pid: int):
        """(memory MB, processor s) of one of this user's processes, or None.  On a Mac the memory is its footprint (as
        in Activity Monitor), which counts what it holds for the GPU."""
        try:
            if self.mac:
                r = _Rusage()
                if self.c.proc_pid_rusage(int(pid), 2, ctypes.byref(r)):
                    return None
                return r.footprint / 2 ** 20, (r.user + r.system) * self.tick
            if os.name == "nt":
                return self._windows(pid)
            pages = int(Path(f"/proc/{pid}/statm").read_text().split()[1])
            f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            return pages * os.sysconf("SC_PAGE_SIZE") / 2 ** 20, (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
        except Exception:                   # noqa: BLE001 - gone, or not ours
            return None

    @staticmethod
    def _windows(pid):
        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [(k, ctypes.c_size_t) for k in (
                "peak", "working", "a", "b", "c", "d", "pagefile", "peakfile", "private")]
        k32 = ctypes.WinDLL("kernel32")
        k32.OpenProcess.restype = ctypes.c_void_p
        h = k32.OpenProcess(0x1000, False, int(pid))          # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return None
        h = ctypes.c_void_p(h)
        try:
            m = Counters(cb=ctypes.sizeof(Counters))
            if not k32.K32GetProcessMemoryInfo(h, ctypes.byref(m), m.cb):
                return None
            q = [ctypes.c_uint64() for _ in range(4)]
            k32.GetProcessTimes(h, *(ctypes.byref(v) for v in q))
            return m.private / 2 ** 20, (q[2].value + q[3].value) / 1e7
        finally:
            k32.CloseHandle(h)

    def sysctl(self, name: str, size: int = 64) -> bytes:
        out, n = ctypes.create_string_buffer(size), ctypes.c_size_t(size)
        ok = self.c.sysctlbyname(name.encode(), out, ctypes.byref(n), None, ctypes.c_size_t(0)) == 0
        return out.raw[:n.value] if ok else b""

    def pressure(self) -> dict:
        """macOS: heat (0 none, 1 moderate, 2 heavy, 3-4 the most), memory pressure (1 none, 2 warning, 4 critical), swap."""
        d = {}
        if not self.mac:
            return d
        if self.token is not None:
            v = ctypes.c_uint64()
            if self.c.notify_get_state(self.token, ctypes.byref(v)) == 0:
                d["heat"] = int(v.value)
        b = self.sysctl("kern.memorystatus_vm_pressure_level")
        if len(b) == 4:
            d["press"] = int.from_bytes(b, "little")
        b = self.sysctl("vm.swapusage")
        if len(b) >= 24:
            d["swap"] = int.from_bytes(b[16:24], "little") >> 20
        return d

    def browsers(self) -> dict:
        """macOS: each running browser's processes together {name: [MB, the largest one's MB, processor s, how many]}: the
        page's own memory, its pictures on the graphics card included, is in there; the page cannot tell it itself."""
        if not self.mac:
            return {}
        pids, name, out = (ctypes.c_int * 8192)(), ctypes.create_string_buffer(128), {}
        n = self.c.proc_listallpids(pids, ctypes.sizeof(pids))
        for pid in pids[:max(0, n)]:
            if self.c.proc_name(pid, name, 128) <= 0:
                continue
            text = name.value.decode(errors="replace")
            kind = next((k for k, heads in self.BROWSERS if text.startswith(heads)), None)
            got = self.process(pid) if kind else None
            if got:
                d = out.setdefault(kind, [0, 0, 0.0, 0])
                d[0] += got[0]; d[1] = max(d[1], got[0]); d[2] += got[1]; d[3] += 1
        return {k: [round(v[0]), round(v[1]), round(v[2], 1), v[3]] for k, v in out.items()}

    def power(self) -> dict:
        """macOS: on battery or not, Low Power Mode, and a processor speed limit where pmset knows one (Intel)."""
        d = {}
        if not self.mac:
            return d
        def ask(what):
            return subprocess.run(["/usr/bin/pmset", "-g", what], capture_output=True, text=True, timeout=5).stdout
        try:
            d["battery"] = "Battery Power" in ask("batt")
            m = re.search(r"^\s*(?:lowpowermode|powermode)\s+(\d+)", ask("live"), re.M)
            if m:
                d["lowpower"] = int(m[1]) == 1
            m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", ask("therm"))
            if m:
                d["speed_limit"] = int(m[1])
        except (OSError, subprocess.SubprocessError):
            pass
        return d

    def machine(self) -> dict:
        d = {"os": sys.platform, "cores": os.cpu_count()}
        if self.mac:
            text = lambda n: self.sysctl(n, 128).split(b"\0")[0].decode(errors="replace")
            d.update(model=text("hw.model"), chip=text("machdep.cpu.brand_string"),
                     gb=int.from_bytes(self.sysctl("hw.memsize"), "little") >> 30)
        return d


def _num(v, n: int = 3):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return round(v, n) if math.isfinite(v) else None


def model_state(sim) -> dict:
    """The run now, read without its lock: a step holds that for seconds, and the recorder must never be one more to
    wait for.  A thing changed while it was read is left out this second."""
    d = {}
    if sim is None:
        return d
    def put(key, make):
        try:
            v = make()
            if v is not None:
                d[key] = v
        except Exception:                   # noqa: BLE001
            pass
    eng = getattr(sim, "engine", None)
    put("run", lambda: str(sim.run_id))
    put("status", lambda: str(sim.status))
    if eng is None:
        return d
    put("mt", lambda: _num(eng.t))
    put("n", lambda: int(eng.nstep))
    put("dt", lambda: _num(eng.dt))
    put("step", lambda: _num(1000 * eng.step_seconds, 1))
    put("x", lambda: _num(sim.real_speed()))
    put("lim", lambda: _num(sim.settings.get("speed_limit")))
    put("lag", lambda: _num(sim.rt_lag, 2))
    if d.get("status") == "running":
        put("ahead", lambda: _num(float(eng.t) - sim.display_t(), 2) if sim.ra_on() else None)
    put("cells", lambda: int(eng.total_cells()))
    put("dx", lambda: _num(eng.env.grid.dx, 1))
    put("patches", lambda: len(eng.patches))
    put("nests", lambda: [_num(p.env.grid.dx, 1) for p in eng.nest_patches()])
    put("zooms", lambda: [[_num(z.chain[-1].env.grid.dx, 1), _num(z.size_km, 2)] for z in eng.zooms])
    put("waiting", lambda: int(sim.lock.waiting))
    return d


def _route(path: str) -> str | None:
    path, _, query = path.partition("?")
    if path == "/api/volume":
        return "volume far" if "far=1" in query else "volume"
    if path.startswith(("/api/perf", "/api/c/socket")):
        return None                         # (its own requests; a socket that stays open)
    if path.startswith("/api/"):
        return "/".join(path.split("/")[2:4])[:24]
    return "files"


class Recorder:
    def __init__(self, root: Path = ROOT, sim=lambda: None, max_mb: float | None = None, every: float = 1.0):
        self.root, self.sim, self.every = Path(root), sim, every
        self.max_mb = max_mb
        self.on = False                     # (read by every request: nothing else is done while it is off)
        self.lock = threading.RLock()
        self.id = self.dir = self.wake = None
        self.files, self.bytes = {}, 0
        self._clear()

    def _clear(self):
        self.reqs, self.open, self.locks = {}, {}, {}

    # ------------------------------------------------------------ on and off
    def start(self) -> dict:
        with self.lock:
            if not self.on:
                self.root.mkdir(parents=True, exist_ok=True)
                name = base = time.strftime("%Y%m%d-%H%M%S")
                for i in range(2, 100):
                    try:
                        (self.root / name).mkdir()
                        break
                    except FileExistsError:
                        name = f"{base}-{i}"
                self._open(name)
            return self.state()

    def _open(self, name: str) -> None:
        self.id, self.dir, self.bytes, self.files = name, self.root / name, 0, {}
        for k in ("server", "page"):
            p = self.dir / f"{k}.jsonl"
            f = self.files[k] = open(p, "ab")
            if f.tell():
                with open(p, "rb") as r:    # (a line cut off by a crash stays a line of its own)
                    r.seek(-1, 2)
                    if r.read(1) != b"\n":
                        f.write(b"\n")
            self.bytes += f.tell()
        self.cap = 1048576 * (self.max_mb or float(os.environ.get("ARHTMODELVIEWER_PERF_MB") or MAX_MB))
        self.heard, self.left, self.seen = time.monotonic(), False, set()
        self._clear()
        self.system = System()
        self.wake = wake = threading.Event()
        self.on = True
        from . import backend
        self._put("server", {"k": "start", "t": _ms(), "pid": os.getpid(), "backend": backend.NAME or "",
                             "python": sys.version.split()[0], "threads": os.environ.get("ARHTMODELVIEWER_CPU_THREADS"),
                             **self.system.machine()})
        if self.on:                         # (not full already)
            threading.Thread(target=self._sample, args=(wake,), name="chase-perf", daemon=True).start()
            log.info("chase performance recording: %s", self.dir)

    def stop(self, why: str = "stopped") -> dict:
        with self.lock:
            if self.on:
                self.on = False
                self.wake.set()
                try:
                    self._write("server", {"k": "end", "t": _ms(), "why": why})
                except OSError:
                    pass
                for f in self.files.values():
                    try:
                        f.close()
                    except OSError:
                        pass
                log.info("chase performance recording ended (%s): %s", why, self.dir)
            return self.state()

    def state(self) -> dict:
        return {"on": self.on, "id": self.id, "dir": f"output/perf/{self.id}" if self.id else None,
                "mb": round(self.bytes / 2 ** 20, 2), "now": _ms()}

    def _write(self, which: str, d: dict) -> None:
        line = json.dumps(d, separators=(",", ":"), allow_nan=False, default=str).encode() + b"\n"
        f = self.files[which]
        f.write(line)
        f.flush()                           # (with the system from here on: it outlives this process)
        self.bytes += len(line)

    def _put(self, which: str, d: dict) -> None:
        with self.lock:
            if not self.on:
                return
            if self.bytes >= self.cap:
                self.stop("size cap")
                return
            try:
                self._write(which, d)
            except (OSError, ValueError) as exc:      # the disk is full, say: never the game's trouble
                log.warning("chase performance recording: %s", exc)
                self.stop("could not write")

    # ------------------------------------------------------------ the page's batches
    def add(self, body: dict) -> dict:
        """One batch from a page: {id, pg (which page), n (its number), sent (its clock), lines, bye}."""
        with self.lock:
            name = str(body.get("id") or "")
            if not self.on and _ID.fullmatch(name) and self._unfinished(name):
                self._open(name)            # the server was started again (a GPU fault, an update): the same recording goes on
            if not self.on or name != self.id:
                return dict(self.state(), on=False)
            pg, n = str(clean(str(body.get("pg"))))[:12], int(body.get("n") or 0)
            self.heard, self.left = time.monotonic(), bool(body.get("bye"))
            if (pg, n) not in self.seen:    # (sent again after its answer was lost: written once)
                self.seen.add((pg, n))
                self._put("page", {"k": "b", "pg": pg, "n": n, "t": _ms(), "sent": _num(body.get("sent"), 1),
                                   "rt": _num(body.get("rt"), 1), "lost": int(body.get("lost") or 0)})
                for d in (body.get("lines") or [])[:600]:
                    if self.on and isinstance(d, dict) and d.get("k") in KINDS:
                        self._put("page", clean(d))
            return self.state()

    def _unfinished(self, name: str) -> bool:
        try:
            with open(self.root / name / "server.jsonl", "rb") as f:
                f.seek(max(0, f.seek(0, 2) - 400))
                last = f.read().strip().split(b"\n")[-1]
        except OSError:
            return False
        return b'"k":"end"' not in last or b"page gone" in last or b"server closed" in last

    # ------------------------------------------------------------ the server's own requests and waits
    def timed(self, path: str, answer):
        """answer() with its time noted under the route's name."""
        route = _route(path)
        if route is None:
            return answer()
        me, t0 = threading.get_ident(), time.perf_counter()
        self.open[me] = (route, t0)
        try:
            return answer()
        finally:
            self.open.pop(me, None)
            self._note(self.reqs, route, 1000 * (time.perf_counter() - t0))

    def lock_wait(self, who: str, wait: float, held: float | None = None) -> None:
        """A request waited ``wait`` s for the run's lock (and kept the model from it for ``held`` s)."""
        self._note(self.locks, who, 1000 * wait)
        if held is not None:
            self._note(self.locks, who + " held", 1000 * held)

    def _note(self, table: dict, key: str, ms: float) -> None:
        with self.lock:
            a = table.setdefault(key, [0, 0.0, 0.0])
            a[0] += 1; a[1] += ms; a[2] = max(a[2], ms)

    # ------------------------------------------------------------ once a second
    def _pids(self) -> dict:
        from .chaseperf import players
        d = {"server": os.getpid()}
        parent = os.environ.get("ARHTMODELVIEWER_PARENT", "")
        if parent.isdigit():
            d["parent"] = int(parent)
        if players.proc is not None and players.proc.pid:
            d["sync"] = players.proc.pid
        return d

    def second(self, late: float = 0.0) -> dict:
        d = {"k": "v", "t": _ms()}
        if late > 0.05:
            d["late"] = round(1000 * late)  # how much longer than a second it took to get to run: this process, or the PC, was held
        d.update(model_state(self.sim()))
        mem = {}
        for name, pid in self._pids().items():
            got = self.system.process(pid)
            if got:
                mem[name] = [round(got[0], 1), round(got[1], 2)]
        d["mem"] = mem
        d.update(self.system.pressure())
        try:
            from . import backend
            if backend.NAME == "metal":
                from .metal import rt
                if rt._LIB is not None:     # (never the first to load it: that is the model's to do)
                    d["metal"] = rt.stats()
            elif backend.NAME == "cuda" and self.sim() is not None:
                from .sim import gpu_held
                d["pool"] = gpu_held() >> 20
        except Exception:                   # noqa: BLE001
            pass
        now = time.perf_counter()
        with self.lock:
            reqs, self.reqs = self.reqs, {}
            locks, self.locks = self.locks, {}
        d["req"] = {k: [v[0], round(v[1] / v[0], 1), round(v[2], 1)] for k, v in reqs.items()}
        if locks:
            d["lock"] = {k: [v[0], round(v[1] / v[0], 1), round(v[2], 1)] for k, v in locks.items()}
        waiting = [[r, round(1000 * (now - t0))] for r, t0 in list(self.open.values()) if now - t0 > 0.5]
        if waiting:
            d["open"] = waiting             # requests asked and not answered yet
        return d

    def _sample(self, wake) -> None:
        due = time.monotonic() + self.every
        browser = power = 0.0
        while not wake.wait(max(0.0, due - time.monotonic())):
            now = time.monotonic()
            try:
                self._put("server", self.second(now - due))
                if now >= browser:
                    browser = now + BROWSER_EVERY
                    got = self.system.browsers()
                    if got:
                        self._put("server", {"k": "br", "t": _ms(), "b": got})
                if now >= power:
                    power = now + POWER_EVERY
                    got = self.system.power()
                    if got:
                        self._put("server", {"k": "power", "t": _ms(), **got})
            except Exception:               # noqa: BLE001 - one bad second, not the recording
                log.exception("chase performance recording")
            with self.lock:                 # (this recording's own thread: not one that was stopped and started meanwhile)
                if self.wake is wake and self.on and time.monotonic() - self.heard > (PAGE_LEFT if self.left else PAGE_GONE):
                    self.stop("page gone")
            due = max(due + self.every, time.monotonic() + 0.2 * self.every)


def _ms() -> int:
    return int(1000 * time.time())


# ================================================================ the reader
def _lines(path: Path):
    """The file's records, and how many lines were no good (the last is cut off after a crash)."""
    out, bad = [], 0
    if path.is_file():
        for raw in path.read_bytes().split(b"\n"):
            if not raw.strip():
                continue
            try:
                d = json.loads(raw)
                if not isinstance(d, dict) or "k" not in d:
                    raise ValueError
                out.append(d)
            except ValueError:
                bad += 1
    return out, bad


def pct(sorted_values, p: float) -> float:
    if not sorted_values:
        return float("nan")
    return sorted_values[min(len(sorted_values) - 1, int(p * len(sorted_values)))]


def load(folder) -> dict:
    folder = Path(folder)
    server, bad_s = _lines(folder / "server.jsonl")
    page, bad_p = _lines(folder / "page.jsonl")
    # the page's clock onto the server's: each batch says when it was sent and when it came.  The trip only ever adds,
    # so the smallest difference of the batches round it is the closest (one far off: the PC slept in between)
    batches, done, take = [], set(), False
    for d in page:
        if d["k"] == "b":
            key = (d.get("pg"), d.get("n"))
            take = key not in done and d.get("sent") is not None
            if take:
                done.add(key)
                batches.append(dict(d, lines=[]))
        elif take:
            batches[-1]["lines"].append(d)
    offs = [b["t"] - b["sent"] for b in batches]
    events = []
    for i, b in enumerate(batches):
        near = [offs[j] for j in range(max(0, i - 4), min(len(offs), i + 5))
                if abs(offs[j] - offs[i]) < 2000 and batches[j]["pg"] == b["pg"]]
        for d in b["lines"]:
            if isinstance(d.get("t"), (int, float)):
                events.append(dict(d, t=d["t"] + min(near), pg=b["pg"]))
    events.sort(key=lambda d: d["t"])
    return {"server": server, "events": events, "batches": batches, "bad": bad_s + bad_p, "folder": folder}


def _frames(events) -> list:
    """Every frame: (its end ms, how long since the one before ms, the page's second, its number there)."""
    out = []
    for s in events:
        if s["k"] == "s":
            t = s["t"]
            for i, v in enumerate(s.get("f") or []):
                t += v / 10
                out.append((t, v / 10, s, i))
    return out


CAUSES = {"volume": "a new storm volume was taken in", "far": "a new far-cloud volume was taken in",
          "tex3d": "3-D cloud data copied to the graphics card", "tex2d": "pictures copied to the graphics card", "buffers": "shapes copied to the graphics card",
          "shader": "shaders were being compiled", "map": "the detailed map was building tiles", "roads": "the roads were rebuilt",
          "buildings": "the buildings were rebuilt", "trees": "the trees were placed again", "lamps": "the street lamps were rebuilt",
          "gc": "the browser cleared out memory (garbage collection)", "resize": "the window changed size", "ground": "the ground's picture changed"}


def _page_causes(ms: float, cpu: float, parts: dict, marks: list, longs: list) -> list:
    """[(ms, words)] of one long frame from the page's own notes, the largest first."""
    out = [(v, f"{CAUSES.get(k, k)} ({v:.0f} ms)") for k, v in parts.items() if v >= max(3.0, 0.1 * ms)]
    out += [(0.05 * ms, CAUSES.get(m, m)) for m in marks]
    for d in longs:
        for name, v in d.get("scripts") or []:
            if v >= max(5.0, 0.2 * ms):
                out.append((0.9 * v, f"page code {name or '(unnamed)'} ran {v:.0f} ms"))
    known = max((v for v, _ in out), default=0.0)
    if cpu >= 0.5 * ms and known < 0.5 * cpu:
        out.append((cpu, f"the game's own frame code took {cpu:.0f} ms, no part of it noted"))
    if cpu < 0.4 * ms and known < 0.4 * ms:
        out.append((0.3 * ms, f"the page itself was idle (its frame took {cpu:.0f} ms): it waited for the graphics card or the browser"))
    return [w for _, w in sorted(out, key=lambda q: -q[0])]


def _server_causes(rows: list, base_step: float | None) -> list:
    """What the server's seconds round a moment show."""
    out = []
    if not rows:
        return ["nothing from the server then (it was not running, or was held)"]
    late = max(r.get("late", 0) for r in rows)
    if late > 400:
        out.append(f"the server itself was held up {late} ms (the whole PC busy, or one long call)")
    step = max((r.get("step") or 0 for r in rows), default=0)
    if base_step and step > 1.8 * base_step and step > 50:
        out.append(f"a long model step ({step:.0f} ms, usually {base_step:.0f})")
    zooms = [(json.dumps(r.get("zooms")), json.dumps(r.get("nests"))) for r in rows if "zooms" in r]
    if len(set(zooms)) > 1:
        out.append("the model's zooms or nests changed")
    for r in rows:
        for k, v in (r.get("lock") or {}).items():
            if v[2] > 150:
                out.append(f"{k.replace(' held', '')} {'held the model' if k.endswith('held') else 'waited for the model'} {v[2]:.0f} ms")
        for k, v in (r.get("req") or {}).items():
            if v[2] > 400:
                out.append(f"request {k} took {v[2]:.0f} ms")
    if max(r.get("heat", 0) for r in rows):
        out.append(f"the Mac was throttling for heat (level {max(r.get('heat', 0) for r in rows)})")
    if max(r.get("press", 1) for r in rows) > 1:
        out.append("the PC was short of memory")
    runs = [r for r in rows if r.get("status") == "running"]
    share = [r["gpu"] for r in rows if "gpu" in r]
    if share and max(share) > 60:
        out.append(f"the model had the GPU busy {max(share):.0f} % of the time")
    if runs and not out:
        out.append(f"nothing unusual: the model running at {runs[-1].get('x') or 0:.2f}x, step {runs[-1].get('step') or 0:.0f} ms")
    elif not runs and not out:
        out.append("nothing unusual (no model running)")
    return list(dict.fromkeys(out))[:5]


def _median(v):
    v = sorted(x for x in v if x is not None)
    return v[len(v) // 2] if v else None


def report(folder) -> str:
    R = load(folder)
    server, events = R["server"], R["events"]
    rows = [d for d in server if d["k"] == "v"]
    secs = [d for d in events if d["k"] == "s" and d.get("f")]
    frames = _frames(events)
    out, warn = [], []
    say = out.append
    if not rows and not frames:
        return f"{R['folder']}: nothing recorded"
    times = [d["t"] for d in rows] + [f[0] for f in frames]
    T0, T1 = min(times), max(times)
    clock = lambda t: time.strftime("%H:%M:%S", time.localtime(t / 1000)) + f" (+{(t - T0) / 60000:.1f} min)"
    head = next((d for d in server if d["k"] == "start"), {})
    pstart = next((d for d in events if d["k"] == "start"), {})
    gpu = next((d["gpu"] for d in events if d["k"] in ("start", "set") and d.get("gpu")), None)   # (known from the first frame on)
    say(f"Recording {Path(R['folder']).name}: {(T1 - T0) / 60000:.1f} min from {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(T0 / 1000))}")
    say(f"  {head.get('chip') or head.get('os', '')} {head.get('model', '')}, {head.get('gb', '?')} GB, {head.get('cores', '?')} cores; "
        f"model on {head.get('backend') or '?'}; page: {gpu or '?'}, {pstart.get('browser') or '?'}")

    # ---- the picture
    hidden = []
    off_at = {}
    for d in events:
        if d["k"] == "hid":
            off_at[d["pg"]] = d["t"]
        elif d["pg"] in off_at and d["k"] in ("vis", "s", "start"):
            hidden.append((off_at.pop(d["pg"]), d["t"]))
    hidden += [(t, T1) for t in off_at.values()]
    if frames:
        def line(name, fs):
            v = sorted(f[1] for f in fs)
            return (f"  {name:<9}{1000 * len(v) / sum(v):7.1f}{pct(v, .5):8.1f}{pct(v, .95):8.1f}{pct(v, .99):8.1f}{v[-1]:9.1f}"
                    f"{sum(1 for x in v if x > 33.5):8d}{sum(1 for x in v if x > 100):7d}")
        say("\nFRAMES (ms between frames; hidden-tab time is left out)")
        cols = f"  {'':<9}{'fps':>7}{'p50':>8}{'p95':>8}{'p99':>8}{'max':>9}{'>33ms':>8}{'>100':>7}"
        say(cols + f"{'model x':>9}{'step ms':>9}{'lag s':>7}{'server GB':>11}{'heat':>6}{'scale':>7}")
        say(line("overall", frames))
        who = list(dict.fromkeys(f[2]["pg"] for f in frames))
        for i, p in enumerate(who if len(who) > 1 else []):     # (host and client on one PC, or a reload)
            say(line(f"page {i + 1}", [f for f in frames if f[2]["pg"] == p]))
        by, rby, sby = {}, {}, {}
        for f in frames:
            by.setdefault(int((f[0] - T0) // 60000), []).append(f)
        for r in rows:
            rby.setdefault(int((r["t"] - T0) // 60000), []).append(r)
        for s in secs:
            sby.setdefault(int((s["t"] - T0) // 60000), []).append(s)
        fmt = lambda v, w, n: f"{'-' if v is None else format(v, f'.{n}f'):>{w}}"
        for m in sorted(set(by) | set(rby)):
            rr = rby.get(m, [])
            mem = [(r.get("mem") or {}).get("server", [None])[0] for r in rr]
            mem = _median(mem)
            tail = (fmt(_median(r.get("x") for r in rr), 9, 2) + fmt(_median(r.get("step") for r in rr), 9, 0)
                    + fmt(_median(r.get("lag") for r in rr), 7, 1) + fmt(mem / 1024 if mem else None, 11, 2)
                    + f"{max((r.get('heat', 0) for r in rr), default=0):>6}" + fmt(_median(s.get("sc") for s in sby.get(m, [])), 7, 2))
            say((line(f"min {m}", by[m]) if m in by else f"  {f'min {m}':<9}{'(no frames: tab hidden, or the page not driving)':<55}") + tail)
        if hidden:
            say(f"  tab hidden {len(hidden)} times, {sum(b - a for a, b in hidden) / 1000:.0f} s in all")
    else:
        say("\nFRAMES: none recorded")

    # ---- the worst moments
    base_step = _median(r.get("step") for r in rows if r.get("status") == "running")
    met = [r for r in rows if r.get("metal")]
    for a, b in zip(met, met[1:]):          # the model's share of the GPU's time in each second
        us = b["metal"].get("gpu_us", 0) - a["metal"].get("gpu_us", 0)
        if us >= 0 and b["t"] > a["t"]:
            b["gpu"] = us / 10 / (b["t"] - a["t"])
    longs = [d for d in events if d["k"] == "long"]
    near = lambda t0, t1, ds: [d for d in ds if t0 <= d["t"] <= t1]
    if frames:
        groups = []
        for f in frames:
            if f[1] > max(33.5, f[2].get("over") or 0):
                if groups and f[0] - f[1] - groups[-1][-1][0] < 2000 and f[0] - groups[-1][0][0] < 10000:
                    groups[-1].append(f)
                else:
                    groups.append([f])
        groups.sort(key=lambda g: -max(f[1] for f in g))
        say(f"\nWORST MOMENTS ({len(groups)} spells with frames over the limit; up to 12 shown)")
        for g in groups[:12]:
            w = max(g, key=lambda f: f[1])
            s, ms = w[2], w[1]
            note = next((q for q in s.get("slow") or [] if q and q[0] == w[3]), None) or [w[3], s.get("cpu", [0, 0])[1], {}, []]
            ls = [d for d in longs if d["pg"] == s["pg"] and d["t"] < w[0] + 20 and d["t"] + d.get("ms", 0) > w[0] - ms - 20]
            asleep = ms > 5000 and any(r.get("late", 0) > 0.6 * ms for r in near(w[0] - ms - 3000, w[0] + 3000, rows))
            say(f"  {clock(w[0] - ms)}  {ms:.0f} ms" + (f", {len(g)} long frames in {(g[-1][0] - g[0][0] + g[0][1]) / 1000:.1f} s" if len(g) > 1 else ""))
            if asleep:
                say("      the whole computer stood still: it was probably asleep")
                continue
            say("      page:   " + "; ".join(_page_causes(ms, note[1], note[2] or {}, note[3] or [], ls)[:4]))
            say("      server: " + "; ".join(_server_causes(near(w[0] - ms - 1200, w[0] + 1300, rows), base_step)))
        # what the long frames have in common
        tally, idle, n = {}, 0, 0
        for s in secs:
            for q in s.get("slow") or []:
                n += 1
                ms = s["f"][q[0]] / 10 if q[0] < len(s["f"]) else 0
                big = [k for k, v in (q[2] or {}).items() if v >= max(3.0, 0.2 * ms)] + list(q[3] or [])
                for k in big:
                    tally[k] = tally.get(k, 0) + 1
                idle += not big and q[1] < 0.4 * ms
        if n:
            top = sorted(tally.items(), key=lambda q: -q[1])[:6]
            say(f"  of {n} long frames: " + ", ".join([f"{100 * v / n:.0f} % {k}" for k, v in top] + [f"{100 * idle / n:.0f} % the page idle, waiting for the graphics card or browser"]))
    did = {}
    for q in secs:
        for k, v in (q.get("did") or {}).items():
            did[k] = did.get(k, 0) + v
    if did:
        total = sum(sum(q["f"]) for q in secs) / 10
        say("  the page's own work, of all the time: " + ", ".join(f"{k} {100 * v / total:.1f} %" for k, v in sorted(did.items(), key=lambda q: -q[1])[:8]))
    slow = []
    for r in sorted((r for r in rows if r.get("status") == "running" and (r.get("step") or 0) > 1.3 * (base_step or 0)), key=lambda r: -r["step"]):
        if all(abs(r["t"] - q["t"]) > 10000 for q in slow):
            slow.append(r)
        if len(slow) == 5:
            break
    if slow:
        say(f"\nLONGEST MODEL STEPS (usually {base_step:.0f} ms)")
        for r in slow:
            say(f"  {clock(r['t'])}  {r['step']:.0f} ms, {r.get('x') or 0:.2f}x: " + "; ".join(_server_causes(near(r["t"] - 1500, r["t"] + 1500, rows), None)))
    waits = {}
    for r in rows:
        for table in ("req", "lock"):
            for k, v in (r.get(table) or {}).items():
                a = waits.setdefault((table, k), [0, 0.0, 0.0])
                a[0] += v[0]; a[1] += v[0] * v[1]; a[2] = max(a[2], v[2])
    if waits:
        say("\nREQUESTS AND WAITS FOR THE MODEL'S LOCK (count, mean ms, longest ms)")
        for (table, k), a in sorted(waits.items(), key=lambda q: -q[1][1])[:14]:
            say(f"  {'lock: ' if table == 'lock' else ''}{k:<22}{a[0]:7d}{a[1] / a[0]:9.1f}{a[2]:9.0f}")

    # ---- from start to end
    def trend(name, pts, unit, n=1, grow=None):
        """The first and last fifth of the time (the first minute, all loading, left out when there is more)."""
        pts = [(t, v) for t, v in pts if v is not None]
        if len(pts) > 1 and pts[-1][0] - T0 > 300000:
            pts = [p for p in pts if p[0] - T0 > 60000]
        if len(pts) < 5:
            return
        a, b = pts[0][0], pts[-1][0]
        w = max((b - a) / 5, 1)
        x, y = _median(v for t, v in pts if t <= a + w), _median(v for t, v in pts if t >= b - w)
        say(f"  {name:<34}{x:10.{n}f} -> {y:.{n}f} {unit}" + (f"  ({100 * (y - x) / x:+.0f} %)" if x else ""))
        if grow and b - a > 300000 and y - x > grow[0] and y > grow[1] * x:
            warn.append(f"{name} grew from {x:.0f} to {y:.0f} {unit} ({(y - x) / ((b - a) / 3.6e6):.0f} {unit} an hour)")
        return x, y
    say("\nFROM START TO END (medians of the first and last fifth)")
    f = trend("frames a second", [(s["t"], 10000 * len(s["f"]) / sum(s["f"])) for s in secs if sum(s["f"])], "fps")
    if f and f[1] < 0.85 * f[0]:
        warn.append(f"the frame rate fell from {f[0]:.0f} to {f[1]:.0f}")
    run = [r for r in rows if r.get("status") == "running"]
    f = trend("model step", [(r["t"], r.get("step")) for r in run], "ms", 0)
    if f and f[0] and f[1] > 1.25 * f[0]:
        warn.append(f"the model's step went from {f[0]:.0f} to {f[1]:.0f} ms (zooms, more storms or heat: compare the zooms and heat)")
    trend("model speed", [(r["t"], r.get("x")) for r in run], "x real time", 2)
    for k, name in (("server", "server memory"), ("sync", "sync process memory"), ("parent", "supervisor memory")):
        trend(name, [(r["t"], (r.get("mem") or {}).get(k, [None])[0]) for r in rows], "MB", 0, (300, 1.15))
    trend("Metal memory in use", [(r["t"], r["metal"].get("used_bytes", 0) / 2 ** 20) for r in met], "MB", 0, (300, 1.15))
    trend("Metal memory idle", [(r["t"], r["metal"].get("idle_bytes", 0) / 2 ** 20) for r in met], "MB", 0, (500, 1.3))
    brs = [d for d in server if d["k"] == "br"]
    for k in sorted({k for d in brs for k in d["b"]}):
        trend(f"{k}, all its processes", [(d["t"], d["b"][k][0]) for d in brs if k in d["b"]], "MB", 0, (400, 1.2))
        trend(f"{k}, the largest process", [(d["t"], d["b"][k][1]) for d in brs if k in d["b"]], "MB", 0, (300, 1.2))
    trend("page script memory (rounded)", [(s["t"], s.get("heap")) for s in secs], "MB", 0, (150, 1.3))
    trend("swap in use", [(r["t"], r.get("swap")) for r in rows], "MB", 0, (500, 1.0))
    trend("frame code (processor)", [(s["t"], (s.get("cpu") or [None])[0]) for s in secs], "ms a frame", 1)
    mac = head.get("os") == "darwin"
    trend("graphics timer" + (" (Mac: reads too high)" if mac else ""), [(s["t"], s.get("gpu")) for s in secs], "ms", 1)
    busy = [r["gpu"] for r in rows if "gpu" in r]
    if busy:
        say(f"  the model's own share of the GPU's time: median {_median(busy):.0f} %, at most {max(busy):.0f} %")

    # ---- warnings
    heat = [r for r in rows if r.get("heat")]
    if heat:
        warn.append(f"heat: macOS reported throttling in {100 * len(heat) / len(rows):.0f} % of the time, first at {clock(heat[0]['t'])}, level {max(r['heat'] for r in heat)} at most")
    power = [d for d in server if d["k"] == "power"]
    if any(d.get("battery") for d in power):
        warn.append("part of it ran on battery")
    if any(d.get("lowpower") for d in power):
        warn.append("Low Power Mode was on: processor and graphics are slowed on purpose")
    if any(d.get("speed_limit", 100) < 100 for d in power):
        warn.append(f"the processor was limited to {min(d.get('speed_limit', 100) for d in power)} % speed")
    if any(r.get("press", 1) > 1 for r in rows):
        warn.append(f"macOS was short of memory in {sum(r.get('press', 1) > 1 for r in rows)} s")
    if len([d for d in server if d["k"] == "start"]) > 1:
        warn.append(f"the server started again {len([d for d in server if d['k'] == 'start']) - 1} times during it")
    pages = list(dict.fromkeys(b["pg"] for b in R["batches"]))
    if len(pages) > 1:
        warn.append(f"{len(pages)} pages wrote it (reloads, or two tabs)")
    for a, b in zip(R["batches"], R["batches"][1:]):
        if a["pg"] == b["pg"] and b["t"] - a["t"] > 8000 and not any(h0 - 3000 < b["t"] and h1 + 3000 > a["t"] for h0, h1 in hidden):
            warn.append(f"nothing from the page for {(b['t'] - a['t']) / 1000:.0f} s at {clock(a['t'])} (stood still, or the PC slept)")
    for a, b in zip(rows, rows[1:]):
        if b["t"] - a["t"] > 5000:
            warn.append(f"nothing from the server for {(b['t'] - a['t']) / 1000:.0f} s at {clock(a['t'])} (held, restarted, or the PC slept)")
    lost = sum(b.get("lost") or 0 for b in R["batches"])
    if lost:
        warn.append(f"{lost} records were lost on the way from the page")
    for d in events:
        if d["k"] == "ev" and d.get("e") == "context lost":
            warn.append(f"the page lost the graphics card at {clock(d['t'])}")
    lag = max((r.get("lag") or 0 for r in run), default=0)
    if lag > 5:
        warn.append(f"the model fell up to {lag:.0f} s behind real time")
    if R["bad"]:
        warn.append(f"{R['bad']} lines could not be read (the last one is cut off after a crash)")
    end = next((d for d in reversed(server) if d["k"] == "end"), None)
    if end is None:
        warn.append("no end was written: it is still going, or the server was closed or crashed")
    elif end.get("why") != "stopped":
        warn.append(f"it ended by itself: {end.get('why')}")
    say("\nWARNINGS")
    out += [f"  - {w}" for w in warn[:30]] or ["  none"]
    return "\n".join(out)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    folder = Path(argv[0]) if argv else max((p for p in ROOT.glob("*") if p.is_dir()), default=None, key=lambda p: p.name)
    if folder is not None and not folder.is_dir() and (ROOT / folder).is_dir():
        folder = ROOT / folder
    if folder is None or not folder.is_dir():
        print(f"No recording: {folder or ROOT}")
        return 1
    print(report(folder))
    return 0


if __name__ == "__main__":
    sys.exit(main())
