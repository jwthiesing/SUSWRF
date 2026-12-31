"""How fast each microphysics scheme and physics suite runs on this Mac's GPU, and which kernels the processor runs for it: the numbers behind the
speeds in a Mac's Physics tab (arhtmodelviewer/metal/speeds.json).  Not run by the test suite.  One storm after another, about 25 s each; leave the
Mac alone meanwhile.

    python tests/mac_speeds.py               all of them (about 20 min); what is already in the file stays
    python tests/mac_speeds.py --again WORD  those with WORD in their name once more
    python tests/mac_speeds.py --limit 4     at most this many now

The storm: one on 64 x 64 km at 1 km (192 x 192 km at 3 km for the suites with a cumulus scheme, which is off on finer grids), 36 minutes, without
radar or pictures.  The first 12 minutes are left out: the kernels are made then.
"""
import argparse
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "arhtmodelviewer" / "metal" / "speeds.json"
SMALL = "small, and nothing to wait for"             # a launch too short to be worth the GPU


def measure(suite: str, mp: int, grid: str) -> tuple[float, list]:
    import numpy as np
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run([sys.executable, str(ROOT / "tests" / "suite_storm.py"), "--backend", "metal", "--suite", suite, "--mp", str(mp), "--grid", grid,
                            "--size", "192" if grid == "3km" else "64", "--minutes", "36", "--every", "12", "--out", tmp],
                           capture_output=True, text=True, timeout=900, env={**os.environ, "ARHTMODELVIEWER_NO_UPDATE": "1"})
        if r.returncode or "fine: " not in r.stdout:
            raise RuntimeError((r.stdout + r.stderr)[-600:])
        d = np.load(next(Path(tmp).glob("metal-*.npz")))
        took, dt = d["took"], d["t"][-1] / len(d["took"])
    late = took[int(round(720 / dt)):]
    cpu = [m[1] for m in re.finditer(r"^  (\w+) x\d+: (.*)$", r.stdout, re.M) if SMALL not in m[2]]
    return round(len(late) * dt / float(late.sum()), 1), sorted(cpu)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--again", default=None)
    ap.add_argument("--limit", type=int, default=0)
    o = ap.parse_args()
    os.environ["ARHTMODELVIEWER_BACKEND"] = "metal"
    sys.path.insert(0, str(ROOT))
    import arhtmodelviewer  # noqa: F401
    from arhtmodelviewer import environment as E
    from arhtmodelviewer.metal import rt
    jobs = [("core", str(k), "", k, "1km") for k in E.MICROPHYSICS if k not in E.mp_not_on_this_mac()]
    for s in E.physics_suites(menu=True):
        jobs.append(("suites", s["id"], s["id"], 28, "1km"))
        if (s["components"].get("cumulus") or "off") != "off":
            jobs.append(("suites_3km", s["id"], s["id"], 28, "3km"))
    d = json.loads(FILE.read_text()) if FILE.exists() else {}
    d["mac"], d["macos"] = rt.device()[0], platform.mac_ver()[0]
    todo = [j for j in jobs if (o.again in f"{j[0]} {j[1]}" if o.again else j[1] not in d.get(j[0], {}))]
    for n, (group, key, suite, mp, grid) in enumerate(todo[:o.limit or None], 1):
        try:
            x, cpu = measure(suite, mp, grid)
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            print(f"{n}/{len(todo)} {group} {key}: FAILED {e}", flush=True)
            continue
        was = d.get(group, {}).get(key, {}).get("x")
        d.setdefault(group, {})[key] = {"x": x, "cpu": cpu}
        FILE.write_text(json.dumps(d, indent=1) + "\n")
        print(f"{n}/{len(todo)} {group} {key}: {x} x" + (f" (was {was})" if was else "") + f"  {' '.join(cpu)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
