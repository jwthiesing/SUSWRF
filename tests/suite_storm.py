"""One storm with a physics suite on this machine: how far it gets, whether its fields stay sound, how long a step takes.
Not run by the test suite (a whole storm is heavy).  Suites are off on the CPU and on a Mac's GPU until runs like these have
been looked at; this turns them on (ARHTMODELVIEWER_TEST_SUITES).

    python tests/suite_storm.py --backend metal --minutes 90 --out DIR         a whole storm, the default suite
    python tests/suite_storm.py --backend cpu --size 24 --steps 3              a quick look
    ... --nest       with a 3:1 nest, 12 km a side, put on the storm after two steps
    ... --suite ""   the built-in core;   --mp 28   its microphysics;   --compare A.npz B.npz   two runs' summaries

DIR gets BACKEND-SUITE.npz: every --every minutes the extremes, the rain and the lowest levels' maps.
"""
import argparse
import collections
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITE = "thompson-mp8-ysu-mm5-noah-rrtmg-legacy-v1"
FIELDS = ("u", "v", "w", "thp", "php", "mup", "p", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr")
MAPS = {"w5km": ("w", 5000.0), "qr": ("qr", 0.0), "qg3km": ("qg", 3000.0), "thp": ("thp", 0.0), "u": ("u", 0.0), "v": ("v", 0.0),
        "qv": ("qv", 0.0)}


def compare(a, b) -> int:
    import numpy as np
    A, B = np.load(a), np.load(b)
    # (matched by time: the two may have been looked at at different intervals)
    A, B = ({k: X[k] for k in X.files} for X in (A, B))
    _, ia, ib = np.intersect1d(np.round(A["t"], 1), np.round(B["t"], 1), return_indices=True)
    n = len(ia)
    if not n:
        print("no time in common")
        return 1
    for X, i in ((A, ia), (B, ib)):
        size = len(X["t"])
        X.update({k: v[i] for k, v in X.items() if k != "took" and v.ndim and len(v) == size})
    print(f"{'min':>5} " + " ".join(f"{k + ' A/B':>21}" for k in ("wmax", "wmin", "qr", "qg", "thpmin")))
    for i in range(n):
        print(f"{A['t'][i] / 60:5.0f} " + " ".join(f"{A[k][i]:10.4g} {B[k][i]:10.4g}" for k in ("wmax", "wmin", "qrmax", "qgmax", "thpmin")))
    for k in (m for m in MAPS if "map_" + m in A and "map_" + m in B):
        x, y = A["map_" + k][n - 1].ravel(), B["map_" + k][n - 1].ravel()
        if x.shape == y.shape and x.std() and y.std():
            print(f"last {k:6s} correlation {np.corrcoef(x, y)[0, 1]:.4f}  rms difference / spread {np.sqrt(((x - y) ** 2).mean()) / x.std():.3f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="cpu", choices=("cpu", "metal", "cuda"))
    ap.add_argument("--suite", default=SUITE)
    ap.add_argument("--mp", type=int, default=28, help="the built-in core's microphysics (with --suite '')")
    ap.add_argument("--grid", default="1km")
    ap.add_argument("--size", type=float, default=96.0, help="km, a fixed square domain")
    ap.add_argument("--minutes", type=float, default=90.0)
    ap.add_argument("--steps", type=int, default=0, help="this many steps instead of --minutes")
    ap.add_argument("--every", type=float, default=5.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--nest", action="store_true", help="a 3:1 nest, 12 km a side, on the storm")
    ap.add_argument("--zoom", type=float, default=0, help="a tornado zoom (High, about 110 m) on the storm from this minute on")
    ap.add_argument("--landuse", type=int, default=0, help="the ground's MODIS class (13: a city; the app itself always has grass)")
    ap.add_argument("--settings", default="{}", help="JSON over the run's settings, a group at a time")
    ap.add_argument("--kernels", action="store_true", help="list the slowest kernels (they are then waited for one by one)")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    o = ap.parse_args()
    if o.compare:
        return compare(*o.compare)
    os.environ.update(ARHTMODELVIEWER_BACKEND=o.backend, ARHTMODELVIEWER_TEST_SUITES="1")
    sys.path.insert(0, str(ROOT))
    import arhtmodelviewer  # noqa: F401
    import cupy as cp
    import numpy as np
    from arhtmodelviewer import backend, sim

    settings = dict(radars=[], grid=o.grid, grid_motion="none", seed=7, sounding=dict(analytic=dict(cape=2500)),
                    domain=dict(mode="fixed", size_km=o.size, size_km_y=o.size, storm_patches=False),
                    physics=dict(suite=o.suite, mp_physics=o.mp), storms=[dict(x=0, y=0, t0_min=0)], fire=dict(on=False))
    if o.nest:
        settings["refine"] = {"ratio": 3, "size_km": 12, "max": 1}
    for k, v in json.loads(o.settings).items():
        settings[k] = {**settings.get(k, {}), **v} if isinstance(v, dict) else v
    if o.landuse:
        import functools
        sim.PhysicsOptions = functools.partial(sim.PhysicsOptions, landuse=o.landuse)
    run = sim.Simulation(settings)
    out = Path(o.out or tempfile.mkdtemp(prefix="suite-storm-"))
    out.mkdir(parents=True, exist_ok=True)
    run.run_dir = out / "run"
    began = time.perf_counter()
    run.build()
    eng = run.engine
    print(f"{backend.describe()}; built in {time.perf_counter() - began:.1f} s; notes: {json.dumps(run.notes)}", flush=True)
    if o.suite and run.env.physics.suite != o.suite:
        print("the suite was refused: see the notes")
        return 2
    z = np.asarray(run.env.z_h)
    spent = collections.Counter()
    if o.kernels:
        _count(o.backend, spent)

    log = collections.defaultdict(list)

    def look() -> bool:
        cp.cuda.Device().synchronize()
        state = eng.patches[0].state
        f = {n: np.asarray(cp.asnumpy(getattr(state, n))) for n in FIELDS if getattr(state, n, None) is not None}
        bad = [n for n, a in f.items() if not np.isfinite(a).all()]
        phys = getattr(getattr(state, "physics", None), "fields", None) or {}
        land = {n: np.asarray(cp.asnumpy(phys[n])) for n in ("tsk", "smois", "sh2o", "tslb", "hfx", "qfx", "pblh", "swdown", "glw")
                if hasattr(phys.get(n), "shape")}
        bad += [f"a nest's {n}" for p in eng.nest_patches() for n in FIELDS if getattr(p.state, n, None) is not None
                and not np.isfinite(np.asarray(cp.asnumpy(getattr(p.state, n)))).all()]
        bad += [n for n, a in land.items() if not np.isfinite(a).all()]
        log["t"].append(eng.t)
        for n in ("w", "thp"):
            log[n + "max"].append(f[n].max())
            log[n + "min"].append(f[n].min())
        for n in ("qc", "qr", "qi", "qs", "qg"):
            log[n + "max"].append(f[n].max() if n in f else 0.0)
        for n, a in land.items():
            log[n + "max"].append(a.max())
            log[n + "min"].append(a.min())
        for name, (n, height) in MAPS.items():
            if n not in f:                                                   # (no graupel in the simpler microphysics)
                continue
            log["map_" + name].append(f[n][int(np.abs(z - height).argmin())].copy())
        print(f"{eng.t / 60:6.1f} min  w {f['w'].min():.1f}..{f['w'].max():.1f}  thp {f['thp'].min():.1f}..{f['thp'].max():.1f}  "
              f"qr {1e3 * f['qr'].max():.2f}  qg {1e3 * log['qgmax'][-1]:.2f} g/kg  "
              + "  ".join(f"{n} {a.min():.4g}..{a.max():.4g}" for n, a in land.items()) + (f"  NOT FINITE: {bad}" if bad else ""), flush=True)
        return not bad

    ok, took, due = look(), [], o.every * 60
    n = 0
    while ok and (n < o.steps if o.steps else eng.t < o.minutes * 60):
        t = time.perf_counter()
        eng.step()
        cp.cuda.Device().synchronize()
        took.append(time.perf_counter() - t)
        n += 1
        if o.nest and n == 2 and not eng.nest_patches():
            print(f"nest asked for: {eng.add_nest(0.0, 0.0)}", flush=True)
        if o.zoom and not eng.zooms and eng.t >= o.zoom * 60:
            w = np.asarray(cp.asnumpy(eng.patches[0].state.w))[int(np.abs(z - 3000.0).argmin())]
            j, i = np.unravel_index(int(w.argmax()), w.shape)
            r, dx = eng.patches[0].rect, eng.env.grid.dx
            eng.tornado_box((r.i0 + i + 0.5) * dx, (r.j0 + j + 0.5) * dx, 8.0, "high")
            print(f"zoom at {eng.t / 60:.1f} min: " + ", ".join(f"{lvl.env.grid.dx:.0f} m" for lvl in eng.zooms[0].chain), flush=True)
        if o.steps:
            print(f"step {n}: {took[-1]:.3f} s", flush=True)
        if eng.t >= due or (o.steps and n == o.steps):
            ok = look()
            due += o.every * 60
    if eng.nest_patches():
        print("nests: " + "; ".join(f"{p.rect.nx} x {p.rect.ny}" for p in eng.nest_patches()))
    name = out / f"{o.backend}-{o.suite or f'core-mp{o.mp}'}.npz"
    np.savez(name, took=took, **{k: np.array(v) for k, v in log.items()})
    late = sorted(took[len(took) // 5:]) or [0.0]
    print(f"{'fine' if ok else 'STOPPED: a field is not finite'}: {n} steps to {eng.t / 60:.1f} min in {sum(took):.0f} s; a step "
          f"{late[len(late) // 2]:.3f} s (median), {late[-1]:.3f} s (worst); {eng.t / max(sum(took), 1e-9):.1f} x real time; {name}")
    if o.backend == "metal":
        from arhtmodelviewer.metal import kernels
        print(kernels.report())
    for k, v in spent.most_common(25):
        print(f"{v:8.2f} s  {k}")
    return 0 if ok else 1


def _count(name, spent):
    """Seconds per kernel, each launch waited for."""
    if name == "metal":
        from arhtmodelviewer.metal import kernels
    elif name == "cpu":
        from arhtmodelviewer.cpu import kernels
    else:
        return
    import cupy as cp
    call = kernels.Function.__call__

    def timed(self, *a, **k):
        t = time.perf_counter()
        r = call(self, *a, **k)
        cp.cuda.Device().synchronize()
        spent[self.name] += time.perf_counter() - t
        return r
    kernels.Function.__call__ = timed


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    import tests  # noqa: F401 - its memory limit
    with sys.modules["arhtmodelviewer_memguard"].turn():           # (one storm at a time on a computer)
        raise SystemExit(main())
