"""The mature nested tornado scene of the Chase GPU harness (python -m tests.chase_gpu_temporal --mature all).

An analytic supercell with a tilted, translating, rotating vortex is evaluated on MODEL grids (1 km run, 333 m and
111 m nests on the run's stretched levels, a 56 m nest on its own), then packed by the real volume.extract(wind=True)
through the detached patches volume.chase_snapshot makes.  So the vertical level spacing, the resampling, the log
codes, the insets and the quality tiers are the game's own; only the storm is made up.  The condensate grows linearly
from zero at a pressure-lowered condensation level, as a saturation adjustment gives it.  Nothing here is product code.
Every snapshot is deterministic: the same scene gives the same bytes.
"""
import json, math, struct
from types import SimpleNamespace as N

import numpy as np

BOX = (-50e3, -50e3, 50e3, 50e3)
MOTION = (12.0, 7.0)             # the storm's, m/s
LCL = 1250.0                     # m
TWIN = (1300.0, 500.0)           # the second vortex from the first, m
WRAP_GAP = -2.4                  # the direction the rain curtain is open to (rad; the southwest)
GAP = 4.0                        # model s between snapshots (2 s on the screen: 2x real time)
FRAMES = 120                     # frames a snapshot
# (id, dx, cells, own levels, how many of its cells it re-centres by)
GRIDS = ((0, 1000.0, 100, False, 1), (1, 1000 / 3, 72, False, 6), (2, 1000 / 9, 108, False, 6), (3, 1000 / 18, 112, True, 6))


def _waves(seed=7, n=48):
    r = np.random.default_rng(seed)
    lam = np.exp(r.uniform(np.log(250.0), np.log(5000.0), n))
    d = r.normal(size=(n, 3)); d[:, 2] *= 0.6
    d /= np.linalg.norm(d, axis=1)[:, None]
    return lam, 2 * np.pi * d / lam[:, None], r.uniform(0, 2 * np.pi, n), (lam / 5000.0) ** 0.4


def _step(a, b, x):
    import cupy as cp
    t = cp.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def storm(X, Y, Z, dx, t, k, twin=False, wrap=False, soak=0.0):
    """Cloud, rain (g/kg) and ground-relative wind (m/s) at world m, model time t, vortex strength k (0 .. 1),
    as a grid of dx m can hold them.  twin: a second, weaker vortex TWIN m from the first (condensate and wind).
    wrap: rain round three quarters of the tornado, close in.
    soak: g/kg of widespread rain out to 9 km, thin enough to see kilometres through."""
    import cupy as cp
    x, y = X - MOTION[0] * t, Y - MOTION[1] * t
    vx, vy = x - 0.25 * Z, y - 0.25 * Z                            # leaning northeast with height
    r = cp.sqrt(vx * vx + vy * vy) + 1.0
    rm = 90.0 + 130.0 * k + 0.12 * Z
    re = cp.sqrt(rm * rm + (0.8 * dx) ** 2)                       # the core this grid holds
    V = 62.0 * k * rm / re
    vt = V * 2 * (r / re) / (1 + (r / re) ** 2) * cp.exp(-Z / 4500.0)
    # the pattern turns with the flow round the core, and sits still in the storm far from it
    a = cp.arctan2(vy, vx) - cp.minimum(vt / r, 0.35) * t
    fade = cp.exp(-(r / 1500.0) ** 2)
    px, py = x + fade * (r * cp.cos(a) - vx), y + fade * (r * cp.sin(a) - vy)
    lam, K, ph, amp = _waves()
    n = cp.zeros_like(px)
    for i in range(len(lam)):
        held = float(np.clip((lam[i] / dx - 3.0) / 3.0, 0, 1))     # under ~4 cells: the grid does not hold it
        if held > 0:
            n += held * amp[i] * cp.sin(K[i, 0] * px + K[i, 1] * py + K[i, 2] * (Z - 3.0 * t) + ph[i])
    n /= math.sqrt(0.5 * float((amp ** 2).sum()))                 # about unit variance
    big = cp.sqrt((x - 1500) ** 2 + (y - 1500) ** 2)
    drop = 420.0 * cp.exp(-(cp.sqrt(x * x + y * y) / 1300.0) ** 2)                   # the wall cloud's lowering
    drop = drop + (LCL + 200.0) * k * (rm / re) ** 2 / (1 + (r / re) ** 2) ** 1.5
    if twin:
        tx, ty = x - TWIN[0] - 0.15 * Z, y - TWIN[1] - 0.15 * Z
        r2 = cp.sqrt(tx * tx + ty * ty) + 1.0
        re2 = cp.sqrt((90.0 + 0.1 * Z) ** 2 + (0.8 * dx) ** 2)
        vt2 = 45.0 * (90.0 + 0.1 * Z) / re2 * 2 * (r2 / re2) / (1 + (r2 / re2) ** 2) * cp.exp(-Z / 4500.0)
        drop = drop + (LCL + 100.0) * 0.8 * ((90.0 + 0.1 * Z) / re2) ** 2 / (1 + (r2 / re2) ** 2) ** 1.5
    zc = LCL - drop + 90.0 * n
    updraft = cp.exp(-(big / 5000.0) ** 3)
    q = 1.7e-3 * cp.maximum(Z - zc, 0.0) * updraft                # g/kg, linear above the condensation level
    q = cp.minimum(q, 3.0 * updraft) * (1 - _step(12500, 14000, Z + 300 * n))
    deck = 0.35 * _step(0, 700, Z - LCL - 350 - 150 * n) * (1 - _step(2600, 3800, Z)) * (1 - _step(6e3, 11e3, big))
    anvil = 0.25 * _step(9800, 10600, Z + 250 * n) * (1 - _step(12200, 12900, Z)) * (1 - _step(14e3, 24e3, cp.hypot(x - 16e3, y - 9e3)))
    q = cp.maximum(cp.maximum(q, deck), anvil)
    # rain: the forward flank and a hook wrapping round the back
    ang = cp.arctan2(y, x)
    hook = 3600.0 + 700.0 * ang
    h = 2.2 * cp.exp(-((big - hook) / 800.0) ** 2) * _step(-0.2, 0.6, ang) * (1 - _step(1.3, 1.9, ang)) * (1 - _step(3500, 5500, Z))
    ff = 3.0 * cp.exp(-((x - 7e3) / 6e3) ** 2 - ((y - 9e3) / 5e3) ** 2) * (1 - _step(7000, 9000, Z))
    if wrap:
        away = cp.abs(cp.angle(cp.exp(1j * (ang - WRAP_GAP))))                     # from the gap in the curtain, rad
        h = cp.maximum(h, 4.0 * cp.exp(-((cp.hypot(x, y) - 750.0) / 260.0) ** 2) * _step(0.5, 1.0, away) * (1 - _step(2000, 4000, Z)))
    if soak: h = cp.maximum(h, soak * (1 - _step(7e3, 11e3, cp.hypot(x, y))) * (1 - _step(3500, 5500, Z)))
    pr = cp.maximum(h, ff) * cp.clip(1 + 0.45 * n, 0.1, 2.5)
    q = cp.where(q < 1e-5, 0, q)
    inflow = 0.25 * vt * cp.exp(-Z / 250.0)
    wu = MOTION[0] - vt * vy / r - inflow * vx / r
    wv = MOTION[1] + vt * vx / r - inflow * vy / r
    if twin: wu, wv = wu - vt2 * ty / r2, wv + vt2 * tx / r2
    ww = 22.0 * updraft * _step(100, 3000, Z) * (1 - _step(10e3, 13e3, Z)) + 0.35 * vt * cp.exp(-(r / re - 1) ** 2) * _step(0, 200, Z)
    return tuple(v.astype(cp.float32) for v in (q, pr, wu, wv, ww))


def _levels(dx, own):
    from arhtmodelviewer.environment import stretched_levels
    from arhtmodelviewer.tornado import vertical_for
    nz, bot = vertical_for(dx, 20000.0, 500.0) if own else (50, 50.0)
    w = stretched_levels(nz, 20000.0, bot, 500.0)
    return 0.5 * (w[1:] + w[:-1])


def hills(X, Y):
    return 90 + 70 * np.sin(X / 2100.0) * np.cos(Y / 1700.0) + 50 * np.sin((X + 2 * Y) / 5200.0) ** 2


def snapshot(t, k, grids=(0, 1, 2, 3), tier=0, terrain=False, **more):
    """One /api/volume packet (bytes) of the scene, in the server's format."""
    import cupy as cp
    from arhtmodelviewer import volume
    from arhtmodelviewer.chaseperf import quality
    fields, patches = {}, {}
    for gid, dx, n, own, snap in GRIDS:
        if gid not in grids: continue
        s = snap * dx
        cx, cy = (round(m * t / s) * s for m in MOTION)
        x0, y0 = cx - n * dx / 2, cy - n * dx / 2
        zh = _levels(dx, own)
        xs, ys = x0 + (np.arange(n) + .5) * dx, y0 + (np.arange(n) + .5) * dx
        hg = hills(*np.meshgrid(xs, ys)).astype(np.float32) if terrain else None
        Z, Y, X = cp.meshgrid(cp.asarray(zh), cp.asarray(ys), cp.asarray(xs), indexing='ij')
        if terrain:
            H = cp.asarray(hg)[None]; Z = H + Z * (1 - H / 20000.0)
        a = dict(zip(('cloud', 'precip', 'wu', 'wv', 'ww'), storm(X, Y, Z, dx, t, k, **more)))
        fields[gid] = N(patch_id=gid, nx=n, ny=n, dx=dx, x0=x0, y0=y0, z_h=zh, ztop=20000.0,
                        hgt=cp.asarray(hg) if terrain else None)
        patches[gid] = N(state=True, detached=a, world_x0=lambda v=x0: v, world_y0=lambda v=y0: v)
    return volume.extract(fields, BOX, 'cloud', patches, wind=True, t=1000.0 + t, drift=MOTION, **quality(tier))


def dump(path):
    """A saved snapshot of a real run (vol3d/t*.npz) moved so its strongest low-level vortex is near 0, 0.  No wind."""
    from pathlib import Path
    from arhtmodelviewer import volume
    p = Path(path)
    with np.load(p) as z:
        key = min({k.split('_')[0] for k in z.files}, key=lambda k: z[k + '_meta'][2])
        m, low = z[key + '_meta'], z[key + '_zeta'][:8].astype(float).mean(0)
    j, i = np.unravel_index(low.argmax(), low.shape)
    vx, vy = m[0] + i * m[2], m[1] + j * m[2]
    cx, cy = (1000.0 * round(v / 1000.0) for v in (vx, vy))
    blob, _ = volume.extract_past(p.parent, float(p.stem[1:]), (cx - 50e3, cy - 50e3, cx + 50e3, cy + 50e3), 'cloud')
    n = struct.unpack('<I', blob[:4])[0]
    h = json.loads(blob[4:4 + n])
    for g in [h] + h['insets']:
        g['box'] = [g['box'][0] - cx, g['box'][1] - cy, g['box'][2] - cx, g['box'][3] - cy]
    h['vortex'] = [vx - cx, vy - cy]
    hb = json.dumps(h).encode()
    return struct.pack('<I', len(hb)) + hb + blob[4 + n:]


def scenes(real=None):
    """name -> dict(snaps [(local frame, snapshot kwargs, blend ms)], shots, frames).  The first snapshot replaces the
    picture; the second comes at frame 2 (after a drawn frame) and starts the blend, then one every FRAMES."""
    def run(n, k, every=FRAMES, **each):
        out, ms = [], 1000.0 * every / 60
        for i in range(n + 1):
            kw = dict(t=GAP * i, k=round(k(i) if callable(k) else k, 3))
            for name, f in each.items(): kw[name] = f(i)
            out.append((0 if i == 0 else 2 + every * (i - 1), kw, 0 if i == 0 else ms))
        return out
    three = lambda *f: [x + d for x in f for d in (0, 1, 2)]
    fine = (0, 1, 2, 3)
    swap = [119, 120, 121, 122, 123, 180, 239, 240, 241, 242, 243, 300]
    S = {
        'mature': dict(snaps=run(3, .85), shots=three(60, 180, 300), frames=330),
        'dust': dict(snaps=run(2, .85), shots=three(60, 180), frames=200),       # full dust and debris (the others: a third)
        # a replay at 8x: a snapshot every half second, dust and debris stepped by the time shown
        'fast': dict(snaps=run(7, .85, every=30), shots=three(60, 180), frames=200),
        # debris against the bright sky from 600 m, hardly any dust: at the run's own speed, and at 8x
        'close': dict(snaps=run(2, .85, every=240), shots=three(120, 240), frames=300),
        'close8': dict(snaps=run(7, .85, every=30), shots=three(60, 180), frames=200),
        # a fast pan (up to 140 deg/s) and a drive (45 m/s) under the low sun: compare with --temporal off, frame by frame
        'pan': dict(snaps=run(1, .85), shots=three(45, 68, 90), frames=110),
        'drive': dict(snaps=run(1, .85), shots=three(60, 100), frames=110),
        'sunset': dict(snaps=run(1, .85), shots=three(60), frames=90),
        # the finest nest goes at 122 and is back at 242: nothing but the tornado's detail should change
        'nests': dict(snaps=run(3, .85, grids=lambda i: fine[:3] if i == 2 else fine), shots=swap, frames=330),
        # the priority level's reduced volume (L2: 136 points, 56 levels, two nests) at 122, and back at 242
        'tier': dict(snaps=run(3, .85, tier=lambda i: int(i == 2)), shots=swap, frames=330),
        'night': dict(snaps=run(1, .85), shots=three(40) + [52, 80], frames=100),
        'grow': dict(snaps=run(4, lambda i: .15 + .2 * i), shots=[30, 120, 240, 360, 450], frames=470),
        'rope': dict(snaps=run(4, lambda i: .85 - .2 * i), shots=[30, 120, 240, 360, 450], frames=470),
        'base': dict(snaps=run(1, .6), shots=three(60), frames=90),
        'hills': dict(snaps=run(1, .85, terrain=lambda i: True), shots=three(60), frames=90),
    }
    # tv_*: the temporal clouds close to the tornado, at night and in rain.  Runs of consecutive frames (the flicker
    # between them counts); the second run crosses a new snapshot at 122.  Cameras: chase_gpu_temporal.html SEEN
    runs = list(range(50, 62)) + list(range(118, 128))
    for name, k, kw in (('tv_w05', .95, {}), ('tv_w15', .95, {}), ('tv_w4', .95, {}), ('tv_cone', .7, {}), ('tv_yaw', .95, {}),
                        ('tv_yawslow', .95, {}), ('tv_pass', .95, {}), ('tv_twin', .85, dict(twin=lambda i: True)),
                        ('tv_wrap', .85, dict(wrap=lambda i: True)), ('tv_wrapin', .85, dict(wrap=lambda i: True))):
        S[name] = dict(snaps=run(2, k, **kw), shots=runs, frames=130)
    # a lightning flash's strokes at 60 .. 74, dark before and long after; the power flashes at 100 .. 125
    S['tv_night'] = dict(snaps=run(1, .95), shots=list(range(54, 84)), frames=90)
    S['tv_moon'] = dict(snaps=run(1, .95), shots=list(range(54, 84)), frames=90)
    S['tv_dark'] = dict(snaps=run(1, .95), shots=list(range(48, 60)), frames=64)
    S['tv_power'] = dict(snaps=run(1, .95), shots=list(range(54, 84)), frames=90)
    for name in ('tv_car', 'tv_cardrive'): S[name] = dict(snaps=run(1, .95), shots=list(range(50, 70)), frames=80)
    # the low sun behind a fast pan / the drive: every frame (short dashes at the horizon come and go)
    S['tv_lowpan'] = dict(snaps=run(1, .85), shots=list(range(40, 100)), frames=110)
    S['tv_lowdrive'] = dict(snaps=run(1, .85), shots=list(range(50, 80)), frames=90)
    # inside the forward flank's rain and hail with the rain-wrapped tornado ahead (a slow Mac's bug report), and the storm from 30 km
    S['soak'] = dict(snaps=run(2, .85, wrap=lambda i: True, soak=lambda i: .5), shots=runs, frames=130)
    S['far30'] = dict(snaps=run(1, .85), shots=three(60), frames=90)
    # the frame-rate stress scenes (tests/chase_stress.py): much of one thing, then of everything.  A new snapshot every
    # second, as real-time chase uploads them; the finest nest leaves and comes back
    busy = dict(every=60, wrap=lambda i: True, soak=lambda i: .8)
    S['st_cloud'] = dict(snaps=run(4, .95, every=60), shots=[120], frames=240)
    S['st_rain'] = dict(snaps=run(4, .95, **busy), shots=[120], frames=240)
    S['st_debris'] = dict(snaps=run(4, .7, every=60), shots=[120], frames=240)
    S['st_all'] = dict(snaps=run(8, .95, grids=lambda i: fine[:3] if i in (3, 6) else fine, **busy), shots=[120, 360], frames=480)
    for i, p in enumerate(real or []):
        S[f'real{i}'] = dict(snaps=[(0, dict(real=str(p)), 0)], shots=three(40, 100), frames=120)
    return S


def packets(names, real=None):
    """The timeline for the page and its packets."""
    known, plan, blobs, seen, at = scenes(real), [], [], {}, 0
    for name in names:
        if name not in known: raise SystemExit(f'--mature: unknown scene {name!r}; have {", ".join(known)}')
        s, ev = known[name], []
        for f, kw, ms in s['snaps']:
            key = json.dumps(kw, sort_keys=True)
            if key not in seen:
                seen[key] = len(blobs)
                blobs.append(dump(kw['real']) if 'real' in kw else snapshot(**kw))
            ev.append([f, seen[key], ms, kw.get('t', 0.0), kw.get('k', .85)])
        plan.append(dict(name=name, start=at, frames=s['frames'], events=ev, shots=s['shots']))
        at += s['frames']
    return dict(scenes=plan, frames=at, motion=MOTION, per=FRAMES), blobs
