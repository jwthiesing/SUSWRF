"""The accuracy check of this Mac's GPU: every kernel a storm uses, on the GPU and on the processor from the same inputs, field by field.

    python -m arhtmodelviewer.metal.check             run it (about half a minute); exit code 0 passed, 10 a kernel is wrong, 2 it did not finish
    python -m arhtmodelviewer.metal.check --if-due    only if it has not run for this macOS, GPU and version of the model
    python -m arhtmodelviewer.metal.check --if-due --again    also if it stopped halfway twice
    python -m arhtmodelviewer.metal.check --show      the last result

Apple's compiler comes with macOS and can change what a kernel gives, and the translation to Metal is ours.  A kernel that is wrong goes on a list
(record.py) and runs on the processor from then on.  verify.py has the comparison and its tolerances; docs/METAL.md the measurements behind them.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import hashlib
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

LONGEST = 1800                     # s: a check that takes longer hangs
PER = 2                            # launches checked of each kernel text in each part of the run


class Checker:
    """kernels.CHECKER during the check: which launches run on both, and what they gave."""

    def __init__(self, failed):
        from concurrent.futures import ThreadPoolExecutor
        from arhtmodelviewer import cpu
        self.builders = ThreadPoolExecutor(cpu.threads())
        self.kernels, self.failed = {}, failed
        self.part, self.per, self.seen, self.texts, self.where = "", PER, collections.Counter(), set(), None

    def made(self, f) -> None:
        """Its processor build started while the storm is still being set up: compiling is most of a first check's time."""
        self.builders.submit(f.same_text)

    def due(self, f) -> bool:
        if f.name in self.failed and self.kernels[f.name]["launches"] >= PER:
            return False
        args = getattr(f, "_args", None)                                    # (each build of a text, by its switches, is a program of its own)
        text = hashlib.sha256((f._spec["body"] + (str(f._pipe.switch(args)) if args else "")).encode()).hexdigest()[:12]
        k = (f.name, text, self.part if self.per > 1 else None)             # (while the storm only grows: a text never seen, once)
        if self.per == 1 and k[:2] in self.texts:
            return False
        self.seen[k] += 1
        self.texts.add(k[:2])
        self.where = text
        return self.seen[k] <= self.per

    def result(self, f, r) -> None:
        from . import verify
        k = self.kernels.setdefault(f.name, dict(status="idle", launches=0, texts=[], fields={}, still=[]))
        k["launches"] += 1
        if self.where not in k["texts"]:
            k["texts"].append(self.where)
        for n, e in r["fields"].items():
            old = k["fields"].get(n)
            new = dict(peak=0.0, change=0.0, slab=0.0, sensitive=0) if e is None else {q: e.get(q, 0) for q in ("peak", "change", "slab", "sensitive")}
            k["fields"][n] = new if old is None else {q: max(old[q], new[q]) for q in new}
        k["still"] = sorted((set(k["still"]) | set(r["still"])) - set(k["fields"]))
        if k["fields"] and k["status"] == "idle":
            k["status"] = "ok"
        why = verify.verdict(r)
        if why:
            k["status"] = "failed"
            self.failed.setdefault(f.name, why)
            if f._vars is None:                                             # (its variables are on the GPU: from the next start, then)
                f.give_up(why)


def storm(checker, say, name: str, physics: dict, grow: float, zoom: str | None = None, extras: bool = False) -> float:
    """A small storm (48 km, 2 km grid) stepped as sim.Simulation._run does, with its radar, map frame and tornado zoom -> its strongest
    updraft (m/s).  ``extras``: a fire, the lift that keeps storms alive and the other ways to start one, for their kernels."""
    import numpy as np
    from arhtmodelviewer import radar as rd
    from arhtmodelviewer import sim, volume
    from . import rt

    def look():
        s._ef_step(); s._ow_step(); s._update_swaths()
        fields = rd.build_fields(e.patches, s.env, s.tornadoes, nests=e.nest_patches(), holes=e.nests.holes() if e.nests else ())
        s._record_tornadoes(e.t)
        for r in s.radars:
            r.vol_start, r.next_cut = e.t - r.volume_seconds / 8, 0         # (the lowest sweeps now)
        s._radar_step(list(fields.values()))
        s._make_frame(fields); s._frames_done()
        volume.extract(fields, (-16.0, -16.0, 16.0, 16.0), "cloud", {p.id: p for p in e.patches + e.nest_patches()}, wind=True)

    def steps(n):
        for _ in range(n):
            e.step(); s._ow_step(); s._wild_step()

    storms, fires = [dict(x=0, y=0, t0_min=0)], []
    if extras:
        storms += [dict(x=-12e3, y=-12e3, kind="tendency", peak_min=5, end_min=30), dict(x=12e3, y=-12e3, kind="bubble")]
        fires = [dict(x=2e3, y=2e3, at_min=0)]
    with tempfile.TemporaryDirectory() as d:
        s = sim.Simulation(dict(
            radars=[dict(icao="KTLX", lat=35.2, lon=-97.6, vcp=212, volume_min=2.5, export=False)], grid="2km", seed=3, grid_motion="rm",
            sounding=dict(analytic=dict(cape=3500)), domain=dict(mode="fixed", size_km=48, size_km_y=48, storm_patches=True),
            physics=dict(dict(suite="", coriolis=True, surface_drag=True), **physics), storms=storms, persistence=1.0 if extras else 0.0,
            map=dict(lat0=35.2, lon0=-97.6), start_time="1999-05-03T21:30:00Z", terrain=dict(on=False), fire=dict(on=extras, ignitions=fires, crown=True)))
        s.run_dir = Path(d)
        say(f"{name}: first steps and radar")
        checker.part, checker.per = f"{name} first", PER
        s.build()
        e = s.engine
        if extras:
            e.opt.cap_easing = 1.0
        steps(2); look()
        say(f"{name}: growing to {grow / 60:.0f} min")
        checker.part, checker.per = f"{name} growing", 1
        while e.t < grow:
            e.step(); s._wild_step()
        say(f"{name}: grown")
        checker.part, checker.per = f"{name} grown", PER
        steps(2); look()
        if zoom:
            say(f"{name}: a tornado zoom on its updraft")
            checker.part = f"{name} zoom"
            w = np.asarray(e.patches[0].state.w).max(0)
            j, i = np.unravel_index(int(w.argmax()), w.shape)
            p, dx = e.patches[0], e.patches[0].env.grid.dx
            e.tornado_box(p.world_x0() + (i + 0.5) * dx, p.world_y0() + (j + 0.5) * dx, 6.0, zoom, snap_km=0.0)
            steps(2); look()
        rt.sync()
        wmax = float(np.asarray(e.patches[0].state.w).max())
        e.release_gpu()
    return wmax


# ------------------------------------------------------------------ faults put in on purpose (--fault, tests)
def broken(msl: str, field: str, how: str) -> str:
    """The kernel's text with every store to ``field`` left out ("skip") or 1 % too large ("scale")."""
    at = msl.rindex("kernel void ")
    head, body, n, out, i = msl[:at], msl[at:], 0, "", 0
    for m in re.finditer(rf"(?<![\w.>])\b{re.escape(field)}\[", body):
        if m.start() < i:
            continue
        j, depth = m.end(), 1
        while depth:
            depth += {"[": 1, "]": -1}.get(body[j], 0)
            j += 1
        op = re.match(r"\s*([-+*/]?)=(?!=)", body[j:])
        if not op:
            continue
        a, z = j + op.end(), body.index(";", j)
        store = body[m.start():j]
        out += body[i:m.start()] + (f"(void)({body[a:z]})" if how == "skip" else f"{store} {op.group(1)}= ({body[a:z]}) * 1.01f")
        i, n = z, n + 1
    if not n:
        raise ValueError(f"the kernel has no store to {field}[...]")
    return head + out + body[i:]


@contextlib.contextmanager
def faults(wanted):
    """Kernels made wrong while this lasts: {kernel: (field, "skip" | "scale")}."""
    from . import translate
    real = translate.spec

    def spec(code, options, name, spill=False, tables=None):
        d = real(code, options, name, spill, tables)
        if name in wanted:
            d = dict(d, msl=broken(d["msl"], *wanted[name]))
        return d
    translate.spec = spec
    try:
        yield
    finally:
        translate.spec = real


# ------------------------------------------------------------------ the result
def table(d) -> str:
    rows = [("kernel", "result", "launches", "fields", "same bits", "largest error", "in", "rounding decides")]
    order = {"failed": 0, "idle": 1, "ok": 2}
    for n, k in sorted(d["kernels"].items(), key=lambda q: (order[q[1]["status"]], q[0])):
        f = k.get("fields", {})
        top = max(f.items(), key=lambda q: q[1]["peak"], default=("", dict(peak=0)))
        cells = sum(e["sensitive"] for e in f.values())
        rows.append((n, {"failed": "WRONG", "idle": "did nothing", "ok": "ok"}[k["status"]], str(k.get("launches", "live")), str(len(f)),
                     str(sum(not e["peak"] and not e["change"] for e in f.values())), f"{top[1]['peak']:.1e}" if top[1]["peak"] else "0", top[0] if top[1]["peak"] else "",
                     f"{cells} cells" if cells else ""))
    w = [max(len(r[c]) for r in rows) for c in range(len(rows[0]))]
    return "\n".join("  ".join(x.ljust(n) for x, n in zip(r, w)).rstrip() for r in rows)


def summary(d) -> str:
    p, k = d["parts"], d["kernels"]
    n = collections.Counter(v["status"] for v in k.values())
    lines = [f"{p['gpu']}, macOS {p['macos']}, ArWen {p['arwen']}, {d['when']}: {n['ok']} kernels right, {n['failed']} wrong"
             + (f", {n['idle']} did nothing" if n["idle"] else "") + (f" ({d['seconds']:.0f} s)" if d.get("seconds") else "")]
    still = {a: v["still"] for a, v in k.items() if v["status"] != "failed" and v.get("still")}
    if still:
        lines.append("Fields no checked launch changed, so nothing is known of them: " + "; ".join(f"{a}: {', '.join(b)}" for a, b in sorted(still.items())))
    if d.get("cpu"):
        lines.append("On the processor anyway: " + ", ".join(d["cpu"]))
    if d.get("not_reached"):
        lines.append("The viewer's own kernels this storm does not use: " + ", ".join(d["not_reached"]))
    for a, why in sorted(d["failed"].items()):
        lines.append(f"WRONG: {a}. {why}. The processor runs it from now on.")
    return "\n".join(lines)


def _own_kernels() -> set:
    """The names of the kernels in the viewer's own sources."""
    names = set()
    for f in Path(__file__).resolve().parents[1].glob("*.py"):
        text = f.read_text(encoding="utf-8")
        names |= set(re.findall(r"__global__ void (\w+)", text)) | set(re.findall(r"""["'](arht_\w+)["']""", text))
    return names - {"bad"}


def run(wanted=None, say=print, suites=()) -> dict:
    """The check, in this process (the Metal backend active, nothing running)."""
    from . import kernels as K
    from . import record
    t0 = time.perf_counter()
    record._FAILED = {}                                                     # every kernel gets its chance again
    failed: dict = {}
    c = K.CHECKER = Checker(failed)
    alone, K.ElementwiseKernel.GPU_ALONE = K.ElementwiseKernel.GPU_ALONE, 1    # (small ones too, which the app sends there when they would wait)
    tell = lambda text: say(f"[{time.perf_counter() - t0:5.1f} s] {text}")
    try:
        with faults(wanted) if wanted else contextlib.nullcontext():
            w = [storm(c, tell, "Milbrandt-Yau storm", dict(mp_physics=9), 1500.0, "high"),
                 storm(c, tell, "Morrison storm, fire", dict(mp_physics=10), 1200.0, extras=True)]
            from arhtmodelviewer.sim import Simulation
            if Simulation._thompson_tables():                               # (the default scheme, where its tables are made)
                w.append(storm(c, tell, "Thompson storm", dict(mp_physics=28), 1500.0))
            w += [storm(c, tell, q, dict(suite=q), 1500.0) for q in suites]
    finally:
        c.builders.shutdown(cancel_futures=True)
        K.CHECKER, K.ElementwiseKernel.GPU_ALONE = None, alone
        record._FAILED = None
    if len(c.kernels) < 50:
        raise RuntimeError(f"only {len(c.kernels)} kernels ran on the GPU")
    if min(w) < 15.0:
        raise RuntimeError(f"the test storm did not grow (updrafts {', '.join(f'{x:.0f}' for x in w)} m/s): most of the microphysics was not checked")
    met = {k for k, _ in K.LAUNCHED}
    return dict(kernels=c.kernels, failed=failed, seconds=time.perf_counter() - t0, not_reached=sorted(_own_kernels() - met),
                cpu=sorted({k for k, on in K.LAUNCHED if on == "cpu"} - set(c.kernels)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m arhtmodelviewer.metal.check", description=__doc__.split("\n\n")[0])
    ap.add_argument("--if-due", action="store_true", help="only when macOS, the GPU or the model's version changed since the last check")
    ap.add_argument("--again", action="store_true", help="with --if-due: also when it did not finish the last two times, or found kernels wrong")
    ap.add_argument("--show", action="store_true", help="print the last result")
    ap.add_argument("--quiet", action="store_true", help="no table of all kernels")
    ap.add_argument("--suite", action="append", default=[], metavar="ID", help="also a storm with this physics suite (its kernels are not checked otherwise)")
    ap.add_argument("--fault", action="append", default=[], metavar="KERNEL:FIELD:skip|scale", help="make a kernel wrong, to test the check (nothing is saved)")
    a = ap.parse_args(argv)
    from arhtmodelviewer import backend
    from . import available, record
    if not available():
        from . import WHY
        print("This Mac's GPU cannot run the model" + (f": {WHY}" if WHY else ""))
        return 2
    why = record.why_due()
    halfway = why is None and record.load().get("partial")
    if halfway and a.again:
        why = "it did not finish before"
    elif a.again and why is None and record.failed():
        why = "some kernels were wrong the last time"
    if a.show or a.if_due and why is None:
        d = record.load() or record.newest()
        if a.show:
            print("no check has run yet" if d is None else (("" if a.quiet else table(d) + "\n\n") + summary(d) + (f"\nThe check is due: {why}" if why else "")))
        if halfway and not a.show:
            print("The check did not finish the last two times.")
            return 2
        return 0
    if backend.NAME != "metal":                                              # (chosen while the package was imported: start again with it)
        if os.environ.get("ARHTMODELVIEWER_BACKEND") == "metal":
            print("the Metal backend is not active")
            return 2
        env = dict(os.environ, ARHTMODELVIEWER_BACKEND="metal")
        try:
            code = subprocess.run([sys.executable, "-m", "arhtmodelviewer.metal.check", *(sys.argv[1:] if argv is None else argv)], env=env,
                                  timeout=None if a.suite or a.fault else LONGEST).returncode
        except subprocess.TimeoutExpired:
            print(f"\nThe check did not finish in {LONGEST / 60:.0f} minutes.")
            return 2
        except KeyboardInterrupt:
            code = -2
        if code in (-2, 130):
            record.put_off()
            return 130
        if code < 0:                                                        # (the GPU took the whole process down)
            print(f"\nThe check was ended by signal {-code}.")
            return 2
        return code
    if a.suite:                                                             # (and the check of a storm without one stays the one on record)
        os.environ["ARHTMODELVIEWER_TEST_SUITES"] = "1"                     # (sim._suite refuses them on a Mac otherwise)
    wanted = {}
    for f in a.fault:
        k, field, how = f.split(":")
        wanted[k] = (field, how)
    print("Checking the GPU's results against the processor's" + (f" ({why})" if why else "") + ("; faults put in on purpose" if wanted else ""), flush=True)
    logging.getLogger("arhtmodelviewer").setLevel(logging.ERROR)
    from arhtmodelviewer import memguard
    memguard.start()
    try:
        with memguard.turn(lambda x: print(x, flush=True)):
            if not wanted:
                record.begun()
            d = run(wanted, lambda x: print("  " + x, flush=True), a.suite)
    except Exception as e:                  # noqa: BLE001 - whatever stopped it: say so, and keep what is known
        import traceback
        traceback.print_exc()
        print(f"\nThe check did not finish: {type(e).__name__}: {e}")
        return 2
    if wanted:
        d.update(parts=record.parts(), when=time.strftime("%Y-%m-%d %H:%M"))
    else:
        record.save(d)
        d = record.load()
    print(("" if a.quiet else "\n" + table(d) + "\n") + "\n" + summary(d))
    return 10 if d["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
