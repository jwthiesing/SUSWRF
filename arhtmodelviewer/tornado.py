"""The tornado zoom: a small box dragged on the map around a tornado (or the mesocyclone where one may form) gets a
chain of nests (nest.py, pinned to it) down to 110, 55, 37, ~10 or ~1 m (DETAIL), and the chain follows the vortex.

The chain: the run's own nests where it has them (refine settings), then as many new levels as it takes (each 2-3x
finer, max_nests 0: only the pin) to reach the detail's spacing; the finest is the box's size, each level out OUT x
its next one in.  The finest has its own vertical levels (nest.VFineEnv, vertical_for): CM1-like, 8-25 m layers
at the ground stretching by at most STRETCH, with LES mixing.  Every FOLLOW_EVERY s the finest grid finds the vortex near where it was -- the strongest
near-ground vertical vorticity (lowest two levels, smoothed over 3 cells) within SEARCH_FRAC of the side -- and
every level's pin moves there (Nests.manage_pins).  No vortex (a box on a mesocyclone that has not made one yet):
the box drifts with its storm (the nearest followed updraft's motion) until one forms.

Its track records, near the vortex, the lowest surface pressure perturbation (where: the page's orange line, like
the "surface pressure minima" of Orf's renderings), the vorticity and the strongest ground-relative wind.

Trajectories: parcels released around it every SEED_EVERY s (a ring 0.6-1.8 km out, 10-400 m up) are carried
forward by the finest grid that holds them (ground-relative winds, RK2), each keeping its path for the 3-D view."""
from __future__ import annotations

import math

import numpy as np

FINE_MAX = 130.0       # m: the finest level ends at or below this...
FINE_MIN = 70.0        # ...and not below this (the model's grids are set up down to 100 m: environment.GRID_PRESETS)
OUT = 2.0              # each new outer level's side over the next one in
FOLLOW_EVERY = 12.0    # s of model time between vortex searches
SEARCH_FRAC = 0.3      # x the finest level's side: how far from the last place the vortex may be found
FOLLOW_ZETA = 0.01     # 1/s near the ground: weaker, and the box stays where it is
NEAR = 1200.0          # m around the vorticity maximum where its pressure minimum and strongest wind are looked for
DRIFT_REACH = 20000.0  # m: the followed updraft whose motion a box without a vortex drifts with
SNAP_KM = 4.0          # km: a new box goes onto the strongest near-ground rotation this near where it was put
CLICK_SNAP_KM = 12.0   # km: ... when put on by a click on the storm (the page's), then onto its mesocyclone if none
CLICK_SNAP_MAX_KM = 25.0
MESO_REACH = 4000.0    # m: how far a box without a vortex follows the near-ground rotation between searches
LOST_WIDEN = 60.0      # s without a vortex before the box looks further for its storm's rotation
MESO_REACH_LOST = 10000.0   # m: that further look
# Near-ground rotation (low_vortex: vertical vorticity on the lowest two levels, a ~1 km mean), not the 0-3 km updraft
# helicity, is what a box is put on and held on: UH is rotation x updraft, so its maximum sits in the rotating
# updraft on the inflow side, km from the tornado under the rear flank -- a box put on a tornado was "aligned"
# 7.8 km into the inflow, and one whose vortex weakened ran off there too.
LOW_ZETA = 0.004       # 1/s (that mean): rotation worth going onto
MESO_UH = 40.0         # m2/s2 of 0-3 km updraft helicity: a low-level mesocyclone (nest.INNER_UH03)
TRACK_MAX = 2000       # points kept on the track
SEED_EVERY = 20.0      # s between parcel releases
SEED_N = 16            # parcels a release
PARCELS_MAX = 320
PATH_MAX = 150         # points on a parcel's path (one a parent step), then it is retired
PARCEL_DT = 3.0        # s: longest RK2 step of the parcels (the winds of the step just taken, held)
PIN = "tornado"
# The vortex core: a ~10 m level inside the zoom's finest (~37 m), on its own vortex only while there is one
# (CORE_ON_WIND, CORE_ON_ZETA on the finest level), looked for every CORE_EVERY s of model time between the finest
# level's own sub-steps and re-centred (CORE_LEAD s of the vortex's motion ahead) when it is REPLACE_PIN of its side
# off -- what it overlaps carried over, so the vortex it resolves goes along.  It starts from the finest level's
# fields (which resolve the core already), so the vortex carries on and sharpens instead of forming again, and goes
# CORE_LOST after the vortex weakens (the finest level keeps what it fed back).
CORE_PIN = "core"
CORE_DX = 10.0          # m: about the core's spacing (the default; 5-25 m)
CORE_KM = 0.8           # km: its box (the default; at most half the zoom's box)
CORE_ON_WIND = 29.0     # m/s near the ground at the vortex (EF0)
CORE_ON_ZETA = 0.1      # 1/s near the ground
CORE_OFF = 0.75         # x those: once placed, it stays until the vortex is weaker than this (no on-off flicker)
CORE_LOST = 45.0        # s weaker than that before it goes
CORE_EVERY = 0.5        # s of model time between its searches
CORE_LEAD = 2.0         # s of the vortex's motion it is placed ahead
# Picking and moving by hand (3.4.4).  A click's snap weighs each rotation by how near the click it is (NEAR_WEIGHT x
# the reach: half its strength there), so the storm clicked on wins over a stronger one farther off.  A zoom moved
# by hand (move_to) stays where it was put for HAND_HOLD s of model time: it still goes onto a vortex inside its box
# but does not wander off to the strongest rotation within MESO_REACH meanwhile.
NEAR_WEIGHT = 0.35
HAND_HOLD = 120.0


def _levels(eng) -> list:
    """The run's own nest levels (its refinement nests), outer first: what a tornado zoom's own chain goes inside --
    not another zoom's (a level a zoom owns, or the Siblings holding the zooms' chains, ends them)."""
    from .nest import Siblings
    out, n = [], eng.nests
    while n is not None and not isinstance(n, Siblings) and getattr(n, "owner", None) is None:
        out.append(n)
        n = n.inner
    return out


# detail: (finest spacing at most, at least (m), the box's usual side (km), the largest ratio between levels); the
# finest level gets its own vertical levels (vertical_for), so "ultra" and "extreme" are close to CM1 tornado runs
# near the ground.  "pc10" and "pc1" (~10 m, ~1 m: the "PC explosion" settings) are suction-vortex and
# debris-scale LES grids: 5:1 steps get there in few levels, their layers start at about their own spacing.  Any box
# size is taken (BOX_MIN_KM.. BOX_MAX_KM, at most FINE_CELLS_MAX cells a side on the finest grid); whether the card
# holds it is up to nest.Nests._room_for, which refuses a level that would not fit and says so in the Log
# "lite" (~350 m) and "medium" (~200 m): for weaker cards, the mesocyclone and a broad tornadic circulation, on the
# run's own levels and mixing like the refinement nests (OWN_LEVELS_MAX)
DETAIL = {"lite": (450.0, 300.0, 20.0, 3), "medium": (260.0, 120.0, 14.0, 3),
          "high": (FINE_MAX, FINE_MIN, 10.0, 3), "ultra": (65.0, 45.0, 6.0, 3), "extreme": (45.0, 30.0, 4.0, 3),
          "pc10": (12.0, 7.0, 2.0, 5), "pc1": (1.25, 0.75, 0.3, 5),
          # between High and Ultra (TARGET_DX: each the chain of whole ratios, largest first, nearest its spacing):
          # from 1 km 100 m = 5 x 2, 83 m = 3 x 2 x 2, 67 m = 5 x 3, 62.5 m = 2 x 2 x 2 x 2 -- the speed target
          # steps through them instead of jumping from Ultra to High (67 m costs ~0.45x a 56 m Ultra of the same box)
          "high100": (106.0, 94.0, 9.0, 5), "high83": (88.0, 78.0, 8.0, 5),
          "ultra67": (70.0, 64.0, 6.5, 5), "ultra62": (64.0, 58.0, 6.0, 5)}
TARGET_DX = {"high100": 100.0, "high83": 1000.0 / 12.0, "ultra67": 1000.0 / 15.0, "ultra62": 62.5}
OUT_MIN = 1.5            # the least a zoom's outer level may be over the next one in (TornadoZoom.set_out)
OUT_HAND_MAX = 3.0       # the most, set by hand (a wider ring feeding the finest box; the speed target stays <= OUT)
OWN_LEVELS_MAX = 150.0    # m: a finest level coarser than this stays on the run's levels (no LES at 200-350 m)
OWN_LEVELS_BELOW = 20.0   # m: zoom levels finer than this get their own levels too, not only the finest
BOX_MIN_KM = 0.05
BOX_MAX_KM = 60.0
FINE_CELLS_MAX = 2048
STRETCH = 1.08         # most a layer may be deeper than the one under it (CM1's usual stretching)


def _plan_greedy(dx: float, hi: float, lo: float, rmax: int) -> list[int]:
    out = []
    while dx > hi:
        r = next((r for r in range(rmax, 1, -1) if dx / r >= lo), 2)
        dx /= r
        out.append(r)
    return out


def plan(dx: float, detail: str = "high", coarse_run: bool = False) -> list[int]:
    """The ratios of the new levels under a grid of dx m to reach the detail's spacing: each step the largest ratio
    (up to the detail's) that stays at or above its finest spacing, 2 when none does.  Under a grid coarser than
    1 km (2 km, 3 km, a regrid's): the ratios (largest first) whose finest spacing is the nearest to what the detail
    gets under 1 km -- the largest-first rule there overshot (High at 74 m and Ultra at 37 m under 2 km, ~3.5x the
    cost of the same detail under 1 km, so a coarser grid made the zooms dearer than it saved).  ``coarse_run``: the
    run's own grid is coarser than 1 km (a zoom inside its refinement nests: their spacing is under 1 km but not the
    1 km run's), the same rule."""
    hi, lo, _, rmax = DETAIL.get(detail, DETAIL["high"])
    out = _plan_greedy(dx, hi, lo, rmax)
    if detail in TARGET_DX:                       # (the details between the presets: always the nearest chain)
        target = TARGET_DX[detail]
        if dx <= hi:
            return []
    elif (dx <= 1000.0 + 1e-6 and not coarse_run) or not out:
        return out
    else:
        ref = _plan_greedy(1000.0, hi, lo, rmax)
        target = 1000.0 / math.prod(ref) if ref else hi
    best = None

    def search(d, seq, top):
        nonlocal best
        if d <= hi:
            if d >= lo - 1e-9:
                key = (abs(math.log(d / target)), len(seq))
                if best is None or key < best[0]:
                    best = (key, list(seq))
            return
        if len(seq) >= 8:
            return
        for r in range(top, 1, -1):
            seq.append(r)
            search(d / r, seq, r)
            seq.pop()

    search(float(dx), [], rmax)
    return best[1] if best is not None else out


def vertical_for(dx: float, ztop: float, dz_top: float) -> tuple[int, float]:
    """(nz, lowest layer m) of a nest of dx m on its own levels: a lowest layer of a fifth of dx (8-25 m), the
    layers growing by at most STRETCH to the run's deepest, the run's top."""
    from .environment import stretched_levels
    dz_bot = min(25.0, max(min(8.0, dx), 0.2 * dx))      # under 8 m (the pc grids): about its own spacing
    for nz in range(40, 600, 2):
        dz = np.diff(stretched_levels(nz, ztop, dz_bot, dz_top))
        if (dz[1:] / dz[:-1]).max() <= STRETCH + 1e-6:
            return nz, dz_bot
    return 600, dz_bot


class TornadoZoom:
    def __init__(self, eng, x: float, y: float, size_km: float, detail: str = "high", core: bool = False,
                 core_dx: float | None = None, core_km: float | None = None, snap_km: float | None = None,
                 share: "TornadoZoom | None" = None, pin: str | None = None):
        """``share``: another zoom of the run whose nest levels this one goes into (several zooms at once: each its
        own pinned nest on every level, ``pin`` its key there), with that zoom's detail and box; it builds none."""
        from .nest import Nests
        self.eng = eng
        self.out = OUT                       # each of its outer levels' side over the next one in (set_out)
        self.out_max = OUT                   # the most the speed target lets it out to (set by hand: its ceiling)
        self.build_cap = None                # an auto zoom building up: the finest it is at for now (sim._az_build)
        self.pin = pin or PIN                # its key in each level's pins (Nests.pins)
        self.id = 1
        self.core = None                     # the vortex core's level (Nests), or None
        self.core_on = False
        self.core_dx, self.core_km = CORE_DX, CORE_KM   # its spacing (m) and box (km) as asked
        self.core_next = -math.inf
        self.core_xy = None                  # where its vortex was last found (pressure minimum)
        self.core_last = None                # (t, x, y) of that, for its motion
        self.core_v = (0.0, 0.0)
        self.core_lost = None
        self.detail = detail if detail in DETAIL else "high"
        self.x, self.y = float(x), float(y)
        if share is not None:
            self.detail, self.size_km = share.detail, share.size_km
            self.chain, self.created = list(share.chain), []
            self._extra_init(eng, snap_km)
            return
        have = _levels(eng)
        dx = have[-1].env.grid.dx if have else eng.env.grid.dx
        ratios = plan(dx, self.detail, eng.env.grid.dx > 1000.0 + 1e-6)
        fine_dx = dx / math.prod(ratios) if ratios else dx
        self.size_km = min(BOX_MAX_KM, FINE_CELLS_MAX * fine_dx / 1000.0, max(BOX_MIN_KM, float(size_km)))
        if not ratios and not have:
            raise ValueError(f"this run's {eng.env.grid.label} grid is already the finest the tornado zoom makes: "
                             "use the 3-D view on it instead")
        ratios, dxs, verts = self._plan_levels(dx, self.detail)
        per = eng.nest_cell_bytes()               # (the storm nests it takes over need no room of their own)
        mine = [(lvl, lvl._storm_nest_under(lvl._parent_rect_at(self.x, self.y))) for lvl in have]
        self.size_km = self._fit_memory(have, ratios, dxs, verts, self.size_km,
                                        extra=sum(n.patch.rect.cells * len(lvl.env.z_h) * per for lvl, n in mine if n))
        sizes = [self.size_km * self.out ** (len(ratios) - 1 - i) for i in range(len(ratios))]
        from .nest import attach_level
        self.created = []
        last = have[-1] if have else None
        for r, s, vert in zip(ratios, sizes, verts):
            lvl = Nests(eng, r, s, 0, parent=last, vertical=vert)
            lvl.owner = self                          # its own chain: its own detail, beside the other zooms'
            if not self.created:
                attach_level(eng, last, lvl)
            else:
                last.inner = lvl
            self.created.append(lvl)
            last = lvl
        self.chain = have + self.created
        self._extra_init(eng, snap_km)
        if core:
            self.set_core(True, core_dx, core_km)

    def _extra_init(self, eng, snap_km) -> None:
        """Its own track, parcels and placement (on the strongest rotation near where it was put) on its chain."""
        self.track: list[list] = []
        self.box_max = self.size_km           # the box it was put on with: the most a resize grows it back to
        self.found = None                    # the last search: x, y, zeta, dp, vmax (None: nothing yet)
        self.lost_since = None               # model time it last had a vortex to hold (None: it has one)
        self.next_follow = eng.t
        self.next_seed = eng.t
        self.px = np.zeros(0)
        self.py = np.zeros(0)
        self.pz = np.zeros(0)
        self.paths: list[list] = []
        self._rng = np.random.default_rng(7)
        # auto-align: onto the strongest near-ground rotation near where it was put (the finest grid there), else
        # just where it was put
        here = [n.patch for lvl in reversed(self.chain) for n in lvl.items] + list(eng.patches)
        snap = SNAP_KM if snap_km is None else min(max(float(snap_km), 0.0), CLICK_SNAP_MAX_KM)
        near = snap_km is not None                # (a click: the rotation nearest it, _pick)
        got = low_vortex(here, self.x, self.y, snap * 1000.0, prefer_near=near) if snap > 0 else None
        on = ""
        if got is not None:
            moved = math.hypot(got[0] - self.x, got[1] - self.y) / 1000.0
            self.x, self.y = got[0], got[1]
            on = f", aligned {moved:.1f} km onto the rotation near the ground ({got[2]:.3f}/s)"
        elif snap_km is not None and snap > 0:
            # a box put on by a click on the storm: no near-ground rotation yet -- onto its low-level mesocyclone
            meso = None
            try:
                meso = meso_near(here, self.x, self.y, snap * 1000.0, prefer_near=True)
            except Exception:
                pass
            if meso is not None:
                moved = math.hypot(meso[0] - self.x, meso[1] - self.y) / 1000.0
                self.x, self.y = meso[0], meso[1]
                on = f", aligned {moved:.1f} km onto the low-level mesocyclone (0-3 km UH {meso[2]:.0f} m2/s2)"
        self._pin(self.x, self.y)
        fe = self.chain[-1].env
        fine = fe.grid
        levels = (f", {fine.nz} levels from {float(fe.z_w[1]):.3g} m at the ground (LES)"
                  if self.chain[-1].vmaps is not None else "")
        eng.note("nest", f"tornado zoom"
                         f" ({self.detail}): {len(self.chain)} nest level(s) down to {fine.dx:.3g} m"
                         f"{levels}, {self.size_km:.3g} km box at {self.x / 1000:.1f}, {self.y / 1000:.1f} km{on}")

    def _plan_levels(self, dx: float, detail: str):
        """(ratios, spacings, vertical) of the new levels under a grid of dx m for ``detail``: the finest on its own
        levels (VFineEnv): isotropic near the ground, LES mixing; so is every level under OWN_LEVELS_BELOW (a ~1 m
        zoom's 6 m level on a 750 m run's 20-400 m layers blew up in its first step, and its NaNs took the 1.2 m
        grid inside it with them)."""
        g = self.eng.env.grid
        ratios = plan(dx, detail, self.eng.env.grid.dx > 1000.0 + 1e-6)
        dxs, verts, d = [], [], dx
        for k, r in enumerate(ratios):
            d /= r
            dxs.append(d)
            own = (k == len(ratios) - 1 and d <= OWN_LEVELS_MAX) or d < OWN_LEVELS_BELOW
            verts.append(vertical_for(d, g.ztop, g.dz_top) if own else None)
        return ratios, dxs, verts

    def change_detail(self, detail: str) -> None:
        """The zoom's detail changed where it is, without redrawing it: the same centre (the vortex it follows, not
        re-snapped), track and parcels.  The levels the two details share (same ratio, same vertical levels) are
        kept with all they resolved; those below are rebuilt from them.  The box keeps its size against the
        detail's usual one (a 1 m zoom's 0.15 km back on 110 m: ~5 km, not 0.15), made smaller if the GPU memory
        left cannot hold it."""
        from .nest import Nests
        eng = self.eng
        detail = detail if detail in DETAIL else "high"
        if detail == self.detail:
            return
        have = self.chain[:len(self.chain) - len(self.created)]
        dx0 = have[-1].env.grid.dx if have else eng.env.grid.dx
        ratios, dxs, verts = self._plan_levels(dx0, detail)
        if not ratios and not have:
            raise ValueError(f"this run's {eng.env.grid.label} grid is already the finest the tornado zoom makes")
        from .nest import snapshot_patch
        core_was = self.core_on
        detail_seeds = []
        if self.core is not None:
            for n in self.core.items:
                s = snapshot_patch(n.patch)
                if s is not None:
                    detail_seeds.append(s)
        self._core_remove("the tornado zoom's detail changed")
        # levels kept: as many as the new detail can build on -- the longest run of the zoom's levels from which its
        # plan reaches its spacing (finer: every level stays and new ones go inside the finest, which carries the
        # tornado it resolves into them; coarser: the levels finer than it go).  Rebuilding the chain from the run's
        # 1 km grid (37 m "extreme" steps by 3, ~10 m by 5: no level in common) threw the tornado away
        # (and only onto the spacing the detail gets on this run's grid: the details' bands overlap now -- a 62.5 m
        # zoom is inside Ultra's 45-65 m, and switching it to Ultra kept it at 62.5 m; levels that go are seeded into
        # the new ones below, so what they resolved is kept either way)
        hi, lo = DETAIL[detail][0], DETAIL[detail][1]
        coarse = self.eng.env.grid.dx > 1000.0 + 1e-6
        r0 = plan(self.eng.env.grid.dx, detail, coarse)
        want = self.eng.env.grid.dx / math.prod(r0) if r0 else self.eng.env.grid.dx
        k = 0
        for kk in range(len(self.created), 0, -1):
            dk = self.created[kk - 1].env.grid.dx
            rk = plan(dk, detail, coarse)
            fin = dk / math.prod(rk) if rk else dk
            if lo - 1e-6 <= fin <= hi + 1e-6 and abs(math.log(fin / want)) < 0.04:
                k = kk
                break
        if k:
            dk = self.created[k - 1].env.grid.dx
            ratios = [lvl.ratio for lvl in self.created[:k]] + plan(dk, detail, self.eng.env.grid.dx > 1000.0 + 1e-6)
            g = self.eng.env.grid
            dxs, d = [], dx0
            for r in ratios:
                d /= r
                dxs.append(d)
            verts = [None] * k + [vertical_for(d, g.ztop, g.dz_top)
                                  if (i == len(ratios) - 1 and d <= OWN_LEVELS_MAX) or d < OWN_LEVELS_BELOW else None
                                  for i, d in enumerate(dxs[k:], start=k)]
        old, size = self.detail, self.size_km * DETAIL[detail][2] / DETAIL[self.detail][2]
        if k and k == len(ratios):                # nothing new: the finest kept level is the zoom's box
            size = self.created[k - 1].size_km
        fine_dx = dxs[-1] if dxs else dx0
        size = min(BOX_MAX_KM, FINE_CELLS_MAX * fine_dx / 1000.0, max(BOX_MIN_KM, size))
        if 0 < k < len(ratios):                   # the new levels fit inside the last one kept
            size = min(size, self.created[k - 1].size_km / self.out ** (len(ratios) - k))
        # fitted (or refused) before anything is taken down, counting what the levels that go hand back
        per = eng.nest_cell_bytes()
        freed = sum(n.patch.rect.cells * len(lvl.env.z_h) * per for lvl in self.created[k:] for n in lvl.items
                    if n.pin == self.pin)
        if k < len(ratios):
            size = self._fit_memory([], ratios[k:], dxs[k:], verts[k:], size, extra=freed)
        for lvl in self.created[k:]:
            for n in lvl.items:
                if n.pin == self.pin:
                    s = snapshot_patch(n.patch)
                    if s is not None:
                        detail_seeds.append(s)
        for lvl in reversed(self.created[k:]):
            lvl.pins.pop(self.pin, None)
            lvl.clear(f"the tornado zoom went to {detail}")
        from .nest import attach_level, detach_level
        parent = self.created[k - 1] if k else (have[-1] if have else None)
        if k:
            parent.inner = None                   # (its own chain below the levels it keeps)
        elif self.created:
            detach_level(eng, parent, self.created[0])   # its whole chain: the other zooms' stay
        self.created = self.created[:k]
        self.detail = detail
        sizes =[size * self.out ** (len(ratios) - 1 - i) for i in range(len(ratios))]
        last = parent
        for r, s, vert in zip(ratios[k:], sizes[k:], verts[k:]):
            lvl = Nests(eng, r, s, 0, parent=last, vertical=vert)
            lvl.owner = self
            if not self.created:
                attach_level(eng, last, lvl)
            else:
                last.inner = lvl
            self.created.append(lvl)
            last = lvl
        self.chain = have + self.created
        self.size_km = size
        # (the box asked for follows the detail's usual box, as the box itself does)
        self.box_max = max(size, getattr(self, "box_max", size) * DETAIL[detail][2] / DETAIL[old][2])
        self.found = None                         # the next search on the new finest grid
        self.next_follow = eng.t
        detail_seeds.sort(key=lambda s: -s["dx"])
        eng._nest_seeds = detail_seeds if detail_seeds else None
        try:
            self._pin(self.x, self.y)
        finally:
            eng._nest_seeds = None
        fe = self.chain[-1].env
        eng.note("nest", f"tornado zoom {old} -> {detail} in place: down to {fe.grid.dx:.3g} m, {size:.3g} km box, "
                         f"{k} level(s) kept, {len(ratios) - k} new")
        if core_was:
            try:
                self.set_core(True, self.core_dx, self.core_km)
            except ValueError as exc:             # (the new finest level is ~10 m itself, or no room left)
                eng.note("nest", f"vortex core not put back: {exc}")

    def _chain_bytes(self, have, ratios, dxs, verts, size_km: float) -> float:
        """GPU bytes of the chain's pinned nests for a box of ``size_km`` (nest.Nests._room_for's measure): the run's
        own levels at their sizes, the new ones at the box's, each level out OUT x its next one in."""
        eng = self.eng
        per_cell = eng.nest_cell_bytes()
        total, n = 0.0, len(ratios)

        def side(km, parent_dx):                   # nest.Nests._side_cells
            c = int(round(km * 1000.0 / parent_dx))
            return max(8, -(-c // 4) * 4)

        for lvl in have:
            total += (side(lvl.size_km, lvl.base.grid.dx) * lvl.ratio) ** 2 * len(lvl.env.z_h) * per_cell
        for k, (r, d, vert) in enumerate(zip(ratios, dxs, verts)):
            nz = vert[0] if vert else len(eng.env.z_h)
            total += (side(size_km * self.out ** (n - 1 - k), d * r) * r) ** 2 * nz * per_cell
        return total

    def _fit_memory(self, have, ratios, dxs, verts, size_km: float, extra: float = 0.0) -> float:
        """The box's side, made smaller until the whole chain fits in the GPU memory left (a 10 m zoom on an 8.4 km box
        sat on "placing..." for good: its 40 m level alone wanted 6.4 GB of 3.5 free, the 8 m one tens of GB).  Too
        big even at BOX_MIN_KM: a ValueError saying so.  ``extra``: bytes about to be handed back (change_detail)."""
        room = self.eng.gpu_room() + extra
        if not math.isfinite(room):
            return size_km
        want = size_km
        for _ in range(40):
            need = self._chain_bytes(have, ratios, dxs, verts, size_km)
            if need <= room:
                break
            if size_km <= BOX_MIN_KM:
                raise ValueError(f"the {self.detail} tornado zoom does not fit in the GPU memory left even with the "
                                 f"smallest box ({need / 2**30:.1f} GB needed, {room / 2**30:.1f} GB free): use a coarser "
                                 "detail, or smaller patches")
            size_km = max(BOX_MIN_KM, size_km * min(0.9, math.sqrt(room / need)))
        if size_km < want - 1e-9:
            self.eng.note("memory", f"tornado zoom box made {size_km:.3g} km (from {want:.3g} km) so its "
                                    f"{len(have) + len(ratios)} levels fit in the GPU memory left ({room / 2**30:.1f} GB)")
        return size_km

    # ---------------------------------------------------------------- the chain
    def _pin(self, x: float, y: float) -> None:
        self.x, self.y = x, y
        for lvl, inner in zip(self.chain, self.chain[1:] + [None]):
            lvl.pins[self.pin] = (x, y)
            lvl.pin_next[self.pin] = inner
        if self.eng.nests is not None:
            self.eng.nests.manage_pins()
        lvl = self.core                           # the vortex core kept inside the finest level as that moves
        n = next((m for m in lvl.items if m.pin == CORE_PIN), None) if lvl is not None else None
        if n is not None and lvl._parent_of(n.parent_rect()) is None:
            lvl.place(lvl._parent_rect_at(*lvl.pins.get(CORE_PIN, (x, y))), None, old=n)

    def rolled_back(self, t: float) -> None:
        """The run went back to model time ``t`` (its nests are gone): its track ends there, the box goes back to where
        its vortex was then, and it looks for it and places its nests again at once."""
        kept = [q for q in self.track if q[0] <= t]
        if len(kept) < len(self.track) and kept and t - kept[-1][0] <= 2.0 * FOLLOW_EVERY:
            self.x, self.y = float(kept[-1][1]), float(kept[-1][2])
            for lvl in self.chain:
                lvl.pins[self.pin] = (self.x, self.y)
        self.track = kept
        self.found = self.lost_since = None
        self.next_follow = self.next_seed = t
        self.core_next, self.core_xy, self.core_last, self.core_v, self.core_lost = -math.inf, None, None, (0.0, 0.0), None
        if self.core is not None:
            self.core.pins.pop(CORE_PIN, None)

    def finest(self):
        """The finest level's pinned nest (its Patch), or None while it is not placed."""
        n = next((m for m in self.chain[-1].items if m.pin == self.pin), None)
        return n.patch if n is not None else None

    def patches(self) -> list:
        """The chain's pinned patches, finest first, then the run's patches."""
        out = []
        for lvl in reversed(self.chain):
            out += [n.patch for n in lvl.items if n.pin == self.pin or lvl.shares.get(self.pin) == n.id]
        return out + list(self.eng.patches)

    def clear(self) -> None:
        self._core_remove(None)
        for lvl in self.chain:
            lvl.pins.pop(self.pin, None)
            lvl.pin_next.pop(self.pin, None)
        for lvl in reversed(self.created):
            lvl.clear("the tornado zoom was removed")
        if self.created:
            from .nest import detach_level
            detach_level(self.eng, self.created[0].parent, self.created[0])   # its own chain: the others' stay
        if self.eng.nests is not None:
            self.eng.nests.manage_pins()           # the run's own levels drop their pinned nests
        self.eng.note("nest", "tornado zoom removed")

    # ---------------------------------------------------------------- following
    def follow(self) -> None:
        from .profiler import PROF
        PROF.lap("step/tornado zooms following: their nests moved onto the vortex")
        self.next_follow = self.eng.t + FOLLOW_EVERY
        p = self.finest()
        if p is None:
            self._pin(self.x, self.y)            # not placed yet (or dropped by a rollback): again
            return
        anc = getattr(self, "anchor", None)
        if anc is not None:
            # holding two vortices (twin tornadoes, a cyclic supercell's old and new mesocyclones: sim._az_twins):
            # the box moves with the storm between them instead of onto the stronger one; its vortex still looked for
            ax, ay, at, vx, vy = anc
            tx, ty = ax + vx * (self.eng.t - at), ay + vy * (self.eng.t - at)
            got = vortex(p, tx, ty, 0.5 * self.size_km * 1000.0)
            if got is not None:
                self.found = got
                self.track.append([round(self.eng.t, 1), round(got[3]), round(got[4]), round(got[5], 2),
                                   round(got[2], 4), round(got[6], 1)])
                del self.track[:-TRACK_MAX]
            self.lost_since = None
            self._pin(tx, ty)
            return
        got = vortex(p, self.x, self.y, SEARCH_FRAC * self.chain[-1]._side_cells() * self.chain[-1].base.grid.dx)
        PROF.lap("step/tornado zooms following: the vortex search")
        if got is None:
            self._drift()
            return
        self.found = got
        x, y, zeta, px, py, dp, vmax = got
        self.track.append([round(self.eng.t, 1), round(px), round(py), round(dp, 2), round(zeta, 4), round(vmax, 1)])
        del self.track[:-TRACK_MAX]
        if zeta >= FOLLOW_ZETA:
            self.lost_since = None
            self._pin(x, y)
        else:
            self._drift()

    def _drift(self) -> None:
        """No vortex to hold on to (yet): the box goes onto the strongest near-ground rotation near it (low_vortex,
        on the finest grid that holds it), else moves with its storm (the nearest followed updraft's motion)."""
        eng = self.eng
        if getattr(self, "lost_since", None) is None:
            self.lost_since = eng.t
        # lost a while: it looks further for its storm's near-ground rotation (it used to look 4 km round itself, then
        # move at the nearest storm's speed -- small errors piled up and the box slid off its storm)
        reach = MESO_REACH if eng.t - self.lost_since < LOST_WIDEN else MESO_REACH_LOST
        if eng.t < getattr(self, "hand_until", -math.inf):
            reach = 0.0                          # (just moved by hand: it stays there, going with its storm)
        got = low_vortex(self.patches(), self.x, self.y, reach) if reach > 0 else None
        if got is not None:
            self._pin(got[0], got[1])
            return
        near = [tr for tr in eng.tracks.live if math.hypot(tr.last[1] - self.x, tr.last[2] - self.y) <= DRIFT_REACH]
        if not near:
            return
        tr = min(near, key=lambda q: math.hypot(q.last[1] - self.x, q.last[2] - self.y))
        vx, vy = tr.velocity(eng.env.storm_motion)
        self._pin(self.x + vx * FOLLOW_EVERY, self.y + vy * FOLLOW_EVERY)

    def box_floor(self) -> float:
        """The smallest box a resize takes it to: its detail's usual box, and room for its vortex core."""
        lo = DETAIL[self.detail][2] if self.detail in DETAIL else BOX_MIN_KM
        if self.core is not None:
            lo = max(lo, 2.0 * float(self.core_km) + 0.2)
        lo = max(lo, float(getattr(self, "twin_floor", None) or 0.0))   # (holding twins: room for both)
        return min(lo, self.box_max)

    def set_box(self, size_km: float) -> float:
        """The box picked by hand for this zoom: its ceiling from now on (the speed target may make it smaller to
        keep up, never bigger), and the zoom resized to it where it is, keeping what it resolved.  Clamped to what
        the finest grid allows (BOX_MIN_KM..BOX_MAX_KM, FINE_CELLS_MAX cells a side) and the vortex core's room.
        Returns the size it has; ValueError if it could not be built (no GPU memory for a bigger box now)."""
        fine_dx = float(self.chain[-1].env.grid.dx) if self.chain else 1000.0
        size = min(BOX_MAX_KM, FINE_CELLS_MAX * fine_dx / 1000.0, max(BOX_MIN_KM, float(size_km)))
        if self.core is not None:
            size = max(size, 2.0 * float(self.core_km) + 0.2)
        old_max = self.box_max
        self.box_max = size
        if abs(size - self.size_km) < 0.02 * self.size_km:
            return self.size_km
        if not self.resize(size):
            self.box_max = old_max
            raise ValueError(f"no room for a {size:.3g} km box now (GPU memory): it stays {self.size_km:.3g} km")
        return self.size_km

    def resize(self, size_km: float) -> bool:
        """The box to ``size_km`` (between box_floor and box_max) where it is, at the same detail: every level of
        its own scaled alike and its nest re-placed on its pin keeping what it resolved (nest.Nests.place with the
        old nest, as when it follows its vortex) -- the finest first when shrinking (each still inside the one out
        of it), the outermost first when growing.  False if nothing changed."""
        eng = self.eng
        size = min(max(float(size_km), self.box_floor()), self.box_max)
        if not self.created or abs(size - self.size_km) < 0.02 * self.size_km:
            return False
        f = size / self.size_km
        order = list(self.created) if f > 1.0 else list(reversed(self.created))
        done = []
        for lvl in order:
            old_km = lvl.size_km
            lvl.size_km = old_km * f
            n = next((m for m in lvl.items if m.pin == self.pin), None)
            if n is not None:
                px, py = lvl.pins.get(self.pin, (self.x, self.y))
                if lvl.place(lvl._parent_rect_at(px, py), None, old=n) is None:
                    lvl.size_km = old_km             # (no room yet: this level and those after it as they were)
                    break
            done.append(lvl)
        if not done:
            return False
        if len(done) < len(order):               # part way: the levels done put back, so the chain stays nested
            for lvl in done:
                lvl.size_km /= f
                n = next((m for m in lvl.items if m.pin == self.pin), None)
                if n is not None:
                    lvl.place(lvl._parent_rect_at(*lvl.pins.get(self.pin, (self.x, self.y))), None, old=n)
            return False
        old = self.size_km
        self.size_km = size
        self.found = None
        self.next_follow = eng.t
        eng.note("nest", f"tornado zoom #{getattr(self, 'id', '?')}: box {old:.3g} -> {size:.3g} km at the same detail "
                         f"({self.detail})")
        return True

    def set_out(self, out: float) -> bool:
        """Its outer levels' sides to ``out`` x the next one in (OUT_MIN..OUT), the finest box as it is: each re-placed
        on its pin keeping what it resolved (nest.Nests.place with the old nest) -- shrinking, the one just outside the
        finest first (each still holds the one inside it), growing, the outermost first.  A cheaper lever than the
        finest box: the middle level of a 56 m Ultra zoom is a quarter of its cost.  False if nothing changed."""
        out = min(max(float(out), OUT_MIN), OUT_HAND_MAX)
        n = len(self.created)
        if n < 2 or abs(out - self.out) < 0.01:
            return False
        want = [self.size_km * out ** (n - 1 - i) for i in range(n)]
        order = list(range(n - 1)) if out > self.out else list(reversed(range(n - 1)))   # (the finest stays)
        old = [lvl.size_km for lvl in self.created]
        done = []
        for i in order:
            lvl = self.created[i]
            lvl.size_km = want[i]
            nn = next((m for m in lvl.items if m.pin == self.pin), None)
            if nn is not None and lvl.place(lvl._parent_rect_at(*lvl.pins.get(self.pin, (self.x, self.y))), None,
                                            old=nn) is None:
                lvl.size_km = old[i]
                for j in done:                    # (part way: the levels done put back)
                    lj = self.created[j]
                    lj.size_km = old[j]
                    mj = next((m for m in lj.items if m.pin == self.pin), None)
                    if mj is not None:
                        lj.place(lj._parent_rect_at(*lj.pins.get(self.pin, (self.x, self.y))), None, old=mj)
                return False
            done.append(i)
        was, self.out = self.out, out
        self.eng.note("nest", f"tornado zoom #{getattr(self, 'id', '?')}: outer boxes x{was:.2f} -> x{out:.2f} of the "
                              f"next one in (its finest box {self.size_km:.3g} km, {self.detail})")
        return True

    def recentre(self, x: float, y: float, reach: float = MESO_REACH) -> None:
        """Back onto ground point (x, y) -- its storm's rotation, from outside (sim.py's auto zoom) -- on the strongest
        near-ground rotation within ``reach`` of it if there is one; searched again from there at once."""
        got = low_vortex(self.patches(), x, y, reach)
        self._pin(*(got[:2] if got is not None else (x, y)))
        self.found = None
        self.next_follow = self.eng.t

    def move_to(self, x: float, y: float, snap_km: float = 0.0) -> dict:
        """Moved by hand onto ground point (x, y) (or, ``snap_km`` > 0, onto the rotation nearest it within that,
        low_vortex/meso_near with prefer_near): every level of its chain re-placed there keeping what it resolved
        where the old and new boxes overlap (nest.Nests.place with the old nest, as when it follows its vortex) --
        no new levels built, so it takes a step's time, not a rebuild's.  It then holds there HAND_HOLD s (_drift).
        Its track and parcels start again when it went further than its box."""
        eng = self.eng
        how = "where it was put"
        if snap_km and snap_km > 0:
            pats = self.patches()
            got = low_vortex(pats, x, y, snap_km * 1000.0, prefer_near=True)
            if got is not None:
                x, y, how = got[0], got[1], f"on the rotation near the ground ({got[2]:.3f}/s)"
            else:
                meso = meso_near(pats, x, y, snap_km * 1000.0, prefer_near=True)
                if meso is not None:
                    x, y, how = meso[0], meso[1], f"on the low-level mesocyclone (0-3 km UH {meso[2]:.0f} m2/s2)"
        d = math.hypot(x - self.x, y - self.y)
        if d > 1000.0 * self.size_km:
            self.track = []
            self._keep(np.zeros(len(self.paths), bool))
        self.anchor = None                       # (holding twins: let go, it is where you put it now)
        self.lost_since = None
        self.hand_until = eng.t + HAND_HOLD
        self._pin(float(x), float(y))
        self.found = None
        self.next_follow = eng.t
        self.next_seed = eng.t
        eng.note("nest", f"tornado zoom #{getattr(self, 'id', '?')} moved {d / 1000.0:.1f} km to "
                         f"{x / 1000:.1f}, {y / 1000:.1f} km, {how} (kept what it resolved where the boxes overlap)")
        return {"x": float(x), "y": float(y), "moved_km": d / 1000.0}

    # ---------------------------------------------------------------- trajectories
    def _seed(self) -> None:
        self.next_seed = self.eng.t + SEED_EVERY
        rng = self._rng
        a = rng.uniform(0.0, 2.0 * math.pi, SEED_N)
        r = rng.uniform(600.0, 1800.0, SEED_N)
        z = np.exp(rng.uniform(math.log(10.0), math.log(400.0), SEED_N))
        self.px = np.concatenate([self.px, self.x + r * np.cos(a)])
        self.py = np.concatenate([self.py, self.y + r * np.sin(a)])
        self.pz = np.concatenate([self.pz, z])
        self.paths += [[] for _ in range(SEED_N)]
        extra = len(self.paths) - PARCELS_MAX
        if extra > 0:
            self._keep(np.arange(len(self.paths)) >= extra)

    def _keep(self, k: np.ndarray) -> None:
        self.px, self.py, self.pz = self.px[k], self.py[k], self.pz[k]
        self.paths = [pth for pth, keep in zip(self.paths, k) if keep]

    def advect(self, dt: float) -> None:
        """The parcels over the parent step just taken (dt s), RK2 in a few sub-steps on the winds now."""
        if self.finest() is None:
            return
        if self.eng.t >= self.next_seed:
            self._seed()
        if not len(self.px):
            return
        pats = self.patches()
        n = max(1, int(math.ceil(dt / PARCEL_DT)))
        h = dt / n
        x, y, z = self.px, self.py, self.pz
        ok = np.ones(len(x), bool)
        for _ in range(n):
            u1, v1, w1 = winds(pats, x, y, z, self.eng.env.motion)
            xm, ym, zm = x + 0.5 * h * u1, y + 0.5 * h * v1, np.maximum(z + 0.5 * h * w1, 2.0)
            u2, v2, w2 = winds(pats, xm, ym, zm, self.eng.env.motion)
            bad = ~np.isfinite(u2)
            ok &= ~bad
            x = np.where(bad, x, x + h * u2)
            y = np.where(bad, y, y + h * v2)
            z = np.where(bad, z, np.maximum(z + h * w2, 2.0))
        self.px, self.py, self.pz = x, y, z
        for i, pth in enumerate(self.paths):
            pth.append((round(float(x[i])), round(float(y[i])), round(float(z[i]))))
        self._keep(ok & (np.array([len(p) for p in self.paths]) < PATH_MAX) & (z < 15000.0))

    # ---------------------------------------------------------------- the page
    def to_json(self) -> dict:
        p = self.finest()
        box = p.to_json() if p is not None else None
        fe = self.chain[-1].env
        waiting = next((lvl.mem_note for lvl in self.chain
                        if lvl.mem_note and not any(n.pin == self.pin for n in lvl.items)), None)
        return {"x": self.x, "y": self.y, "size_km": self.size_km, "dx": fe.grid.dx, "detail": self.detail,
                "nz": fe.grid.nz, "dz0": float(fe.z_w[1]), "waiting": waiting if box is None else None,
                "box": [box["x0"], box["y0"], box["x1"], box["y1"]] if box else None,
                "found": ({"x": self.found[0], "y": self.found[1], "zeta": self.found[2], "dp": self.found[5],
                           "vmax": self.found[6]} if self.found else None),
                "track": self.track[-600:], "core": self._core_json(),
                "max_detail": getattr(self, "max_detail", None), "box_max": getattr(self, "box_max", None),
                "pinned": bool(getattr(self, "pinned", False)), "out": round(float(getattr(self, "out", OUT)), 2),
                "out_max": round(float(getattr(self, "out_max", OUT)), 2),
                "building": getattr(self, "build_cap", None),
                "twin": bool(getattr(self, "twin", None))}

    # ---------------------------------------------------------------- the vortex core
    def set_core(self, on: bool, dx: float | None = None, km: float | None = None) -> None:
        """The vortex core on (it goes onto the vortex whenever there is one) or off: ``dx`` its spacing (m, about;
        5-25), ``km`` its box (at most half the zoom's).  A running core asked for another spacing or box is built
        again from the level outside it (which carries the tornado into it again)."""
        if not on:
            self._core_remove("turned off")
            return
        want_dx = min(25.0, max(5.0, float(dx))) if dx else self.core_dx
        want_km = min(5.0, max(0.2, float(km))) if km else self.core_km
        if self.core is not None:
            if abs(want_dx - self.core_dx) < 0.5 and abs(want_km - self.core_km) < 0.01:
                return
            self._core_remove(f"rebuilt at ~{want_dx:g} m, {want_km:g} km")
        self.core_dx, self.core_km = want_dx, want_km
        from .nest import Nests
        fin = self.chain[-1]
        fdx = fin.env.grid.dx
        if fin.inner is not None:
            raise ValueError("the zoom's finest level already has a level inside it")
        if fdx < 1.5 * self.core_dx:
            raise ValueError(f"the zoom's finest grid is {fdx:.3g} m already: a ~{self.core_dx:g} m core goes inside a "
                             f"grid of at least {1.5 * self.core_dx:.0f} m (Ultra ~55 m or Extreme ~37 m)")
        r = max(2, int(round(fdx / self.core_dx)))
        d = fdx / r
        g = self.eng.env.grid
        vert = vertical_for(d, g.ztop, g.dz_top)
        size = min(self.core_km, self.size_km / self.out, FINE_CELLS_MAX * d / 1000.0)
        if size < self.core_km - 1e-6:
            self.eng.note("nest", f"vortex core box {size:.3g} km (asked {self.core_km:g}): at most half the zoom's box")
        size = self._fit_memory([], [r], [d], [vert], size)
        lvl = Nests(self.eng, r, size, 0, parent=fin, vertical=vert)
        fin.inner = lvl
        lvl.before_step = self._core_tick
        lvl.replace_pin = 0.28                    # re-placed less often: Gaussian centroid avoids sub-vortex jitter
        self.core, self.core_on = lvl, True
        self.core_next, self.core_xy, self.core_last, self.core_v, self.core_lost = -math.inf, None, None, (0.0, 0.0), None
        self.eng.note("nest", f"vortex core on: {d:.3g} m on {vert[0]} levels from {vert[1]:.3g} m, a {size:.3g} km box "
                              f"that goes onto the zoom's vortex while it is EF0 or stronger and follows it every "
                              f"{CORE_EVERY:g} s")

    def _core_remove(self, why) -> None:
        lvl = self.core
        self.core_on = False
        if lvl is None:
            return
        lvl.before_step = None
        lvl.pins.pop(CORE_PIN, None)
        lvl.clear(f"the vortex core: {why}" if why else "the tornado zoom was removed")
        if lvl.parent is not None and lvl.parent.inner is lvl:
            lvl.parent.inner = None
        self.core = None
        if why:
            self.eng.note("nest", f"vortex core off ({why})")

    def _core_tick(self, t: float) -> None:
        """Between the finest level's sub-steps: every CORE_EVERY s, the vortex looked for on the zoom's finest level
        (always stepping, so always current) near where the core last had it -- the core's own grid only sharpens
        where its centre is -- and the core put onto it / kept on it, or taken off once it has weakened.  (Looked for
        on the core alone, a core left outside its parent when the zoom re-centred kept finding the vortex it froze
        with: never stepped again, never taken off.)"""
        lvl = self.core
        if lvl is None or t < self.core_next:
            return
        self.core_next = t + CORE_EVERY
        fin = self.finest()
        if fin is None:
            return
        n = next((m for m in lvl.items if m.pin == CORE_PIN), None)
        ref = self.core_xy or ((self.found[3], self.found[4]) if self.found else (self.x, self.y))
        fside = self.chain[-1]._side_cells() * self.chain[-1].base.grid.dx
        got = vortex(fin, ref[0], ref[1], SEARCH_FRAC * fside, gaussian_sigma=2.8)
        k = CORE_OFF if n is not None else 1.0
        if got is not None and got[6] >= k * CORE_ON_WIND and got[2] >= k * CORE_ON_ZETA:
            # Focus on the Gaussian-smoothed average center of the vortmax (got[0], got[1])
            px, py = got[0], got[1]
            if n is not None and lvl._parent_of(n.parent_rect()) is not None:
                d = n.patch.to_json()
                half = 0.5 * (d["x1"] - d["x0"])
                if abs(px - 0.5 * (d["x0"] + d["x1"])) < 0.6 * half and abs(py - 0.5 * (d["y0"] + d["y1"])) < 0.6 * half:
                    fine = vortex(n.patch, px, py, 0.35 * half, gaussian_sigma=4.5)  # Gaussian centroid on the core grid
                    if fine is not None:
                        px, py = 0.6 * px + 0.4 * fine[0], 0.6 * py + 0.4 * fine[1]
            # Temporal EMA smoothing on core center so sub-vortex orbits do not make the core box jump around
            if self.core_xy is not None and math.hypot(px - self.core_xy[0], py - self.core_xy[1]) < 450.0:
                px = 0.65 * self.core_xy[0] + 0.35 * px
                py = 0.65 * self.core_xy[1] + 0.35 * py
            if self.core_last is not None and t - self.core_last[0] > 0.05:
                dt = t - self.core_last[0]
                vx, vy = (px - self.core_last[1]) / dt, (py - self.core_last[2]) / dt
                sp = math.hypot(vx, vy)
                if sp > 40.0:
                    vx, vy = vx * 40.0 / sp, vy * 40.0 / sp
                self.core_v = (0.82 * self.core_v[0] + 0.18 * vx, 0.82 * self.core_v[1] + 0.18 * vy)
            self.core_last, self.core_xy, self.core_lost = (t, px, py), (px, py), None
            if n is None:
                self.eng.note("nest", f"vortex core placed on the vortex at {px / 1000:.2f}, {py / 1000:.2f} km "
                                      f"({got[6]:.0f} m/s, {got[2]:.2f}/s on the {self.chain[-1].env.grid.dx:.3g} m grid)")
            target = (px + self.core_v[0] * CORE_LEAD, py + self.core_v[1] * CORE_LEAD)
            lvl.pins[CORE_PIN] = target
            cs = getattr(self, "_core_seeds", None)
            if n is None and cs is not None:
                self._core_seeds = None
                if t <= cs[0] and cs[1]:
                    self.eng._nest_seeds = cs[1]
            try:
                if n is not None and lvl._parent_of(n.parent_rect()) is None:
                    lvl.place(lvl._parent_rect_at(*target), None, old=n)   # its parent moved off it: back inside at once
                lvl._pins_here()
            finally:
                if getattr(self.eng, "_nest_seeds", None) is not None:
                    self.eng._nest_seeds = None
        elif n is not None:
            if self.core_lost is None:
                self.core_lost = t
            elif t - self.core_lost >= CORE_LOST:
                lvl.pins.pop(CORE_PIN, None)
                lvl.drop(n, "the vortex weakened below EF0")
                self.core_xy = self.core_last = self.core_lost = None
                self.core_v = (0.0, 0.0)
                self.eng.note("nest", "vortex core taken off: the vortex weakened below EF0")

    def _core_json(self):
        lvl = self.core
        if lvl is None:
            return {"on": False}
        n = next((m for m in lvl.items if m.pin == CORE_PIN), None)
        d = n.patch.to_json() if n is not None else None
        return {"on": True, "dx": lvl.env.grid.dx, "ask_dx": self.core_dx, "km": lvl.size_km, "placed": n is not None,
                "box": [d["x0"], d["y0"], d["x1"], d["y1"]] if d else None,
                "x": self.core_xy[0] if self.core_xy else None, "y": self.core_xy[1] if self.core_xy else None}

    def paths_json(self) -> dict:
        return {"t": self.eng.t, "paths": [[c for pt in pth for c in pt] for pth in self.paths if len(pth) >= 2],
                "track": self.track}


def vortex(patch, x: float, y: float, radius: float, gaussian_sigma: float | None = None):
    """Near ground point (x, y) in ``patch``: Gaussian-smoothed near-ground vertical vorticity (lowest two levels)
    within ``radius`` and clear of the nest's boundary zone, finding the vorticity-weighted average center (centroid)
    of the vortmax region rather than a noisy single-cell peak, then within NEAR of it the lowest surface pressure
    perturbation and strongest ground-relative wind.
    (x, y, zeta, px, py, dp hPa, vmax m/s), or None."""
    import cupy as cp
    from cupyx.scipy import ndimage as cnd
    st, env = patch.state, patch.env
    dx = float(env.grid.dx)
    x0, y0 = patch.world_x0(), patch.world_y0()
    uc = 0.5 * (st.u[:2, :, 1:] + st.u[:2, :, :-1])
    vc = 0.5 * (st.v[:2, 1:, :] + st.v[:2, :-1, :])
    zeta_raw = getattr(env, "cyc", 1.0) * (cp.gradient(vc, dx, axis=2) - cp.gradient(uc, dx, axis=1)).mean(axis=0)
    sig = float(gaussian_sigma) if gaussian_sigma is not None else max(2.2, min(6.5, 90.0 / max(dx, 1.0)))
    zeta = cnd.gaussian_filter(zeta_raw, sigma=sig, mode="nearest")
    ny, nx = zeta.shape
    jj, ii = cp.mgrid[0:ny, 0:nx]
    X = x0 + (ii + 0.5) * dx
    Y = y0 + (jj + 0.5) * dx
    edge = 8
    inner = (ii >= edge) & (ii < nx - edge) & (jj >= edge) & (jj < ny - edge)
    look = inner & ((X - x) ** 2 + (Y - y) ** 2 <= radius ** 2)
    if not bool(look.any()):
        return None
    k = int(cp.argmax(cp.where(look, zeta, -cp.inf)))
    j, i = divmod(k, nx)
    peak_x, peak_y, zmax = float(X[j, i]), float(Y[j, i]), float(zeta[j, i])
    # Average center (Gaussian-smoothed vorticity centroid) of the vortmax cluster
    core_r = max(4.0 * dx, min(360.0, 0.4 * radius))
    cluster = look & ((X - peak_x) ** 2 + (Y - peak_y) ** 2 <= core_r ** 2) & (zeta >= 0.55 * zmax) & (zeta > 0)
    w_sum = float(cp.where(cluster, zeta, 0.0).sum())
    if w_sum > 1e-6:
        zx = float(cp.where(cluster, zeta * X, 0.0).sum() / w_sum)
        zy = float(cp.where(cluster, zeta * Y, 0.0).sum() / w_sum)
    else:
        zx, zy = peak_x, peak_y
    near = inner & ((X - zx) ** 2 + (Y - zy) ** 2 <= NEAR ** 2)
    p0 = st.p[0]
    pp = p0 - p0.mean()
    pp_s = cnd.gaussian_filter(pp, sigma=max(1.5, sig * 0.7), mode="nearest")
    k2 = int(cp.argmin(cp.where(near, pp_s, cp.inf)))
    j2, i2 = divmod(k2, nx)
    px, py = 0.75 * zx + 0.25 * float(X[j2, i2]), 0.75 * zy + 0.25 * float(Y[j2, i2])
    mx, my = env.motion
    speed = cp.sqrt((uc[0] + mx) ** 2 + (vc[0] + my) ** 2)
    vmax = float(cp.where(near, speed, 0.0).max())
    return zx, zy, zmax, px, py, float(pp[j2, i2]) / 100.0, vmax


def _window(p, x: float, y: float, reach: float, pad: int):
    """The cells of patch ``p`` within ``reach`` m of (x, y) plus ``pad`` cells: (j0, j1, i0, i1), or None if (x, y)
    is not in it.  The searches below look at that window, not the whole patch (a run patch is ~1000 cells a side)."""
    dx = float(p.env.grid.dx)
    x0, y0 = p.world_x0(), p.world_y0()
    nx, ny = p.rect.nx, p.rect.ny
    if not (x0 <= x <= x0 + nx * dx and y0 <= y <= y0 + ny * dx):
        return None
    r = int(math.ceil(reach / dx)) + pad
    ci, cj = int((x - x0) / dx), int((y - y0) / dx)
    return max(0, cj - r), min(ny, cj + r + 1), max(0, ci - r), min(nx, ci + r + 1)


def _pick(val, X, Y, look, x: float, y: float, reach: float, prefer_near: bool):
    """The cell of the largest ``val`` where ``look`` (weighted by nearness to (x, y) when ``prefer_near``)."""
    import cupy as cp
    if not prefer_near:
        k = int(cp.argmax(cp.where(look, val, -cp.inf)))
        return divmod(k, val.shape[1])
    score = val / (1.0 + ((X - x) ** 2 + (Y - y) ** 2) / (NEAR_WEIGHT * reach) ** 2)
    k = int(cp.argmax(cp.where(look, score, -cp.inf)))
    j, i = divmod(k, val.shape[1])
    # the weight leans the pick toward the click: back onto that rotation's own peak (within ~1.5 km of it)
    r = max(3.0 * float(X[0, 1] - X[0, 0]) if X.shape[1] > 1 else 0.0, 1500.0)
    own = look & ((X - X[j, i]) ** 2 + (Y - Y[j, i]) ** 2 <= r * r)
    k = int(cp.argmax(cp.where(own, val, -cp.inf)))
    return divmod(k, val.shape[1])


def low_vortex(patches, x: float, y: float, reach: float, prefer_near: bool = False):
    """(x, y, zeta) of the strongest near-ground rotation -- vertical vorticity on the lowest two levels, a ~1 km mean
    (at least 3 cells) -- within ``reach`` m of (x, y), on the first of ``patches`` (finest first) that holds (x, y)
    with a state; None below LOW_ZETA.  ``prefer_near``: of several, the one nearest (x, y) unless a farther one is
    much stronger (_pick); a weaker one is never taken below LOW_ZETA."""
    import cupy as cp
    from cupyx.scipy import ndimage as cnd
    for p in patches:
        st, env = getattr(p, "state", None), p.env
        if st is None:
            continue
        dx = env.grid.dx
        size = max(3, int(round(1000.0 / dx))) | 1
        win = _window(p, x, y, reach, size + 4)
        if win is None:
            continue
        j0, j1, i0, i1 = win
        uc = 0.5 * (st.u[:2, j0:j1, i0 + 1:i1 + 1] + st.u[:2, j0:j1, i0:i1])
        vc = 0.5 * (st.v[:2, j0 + 1:j1 + 1, i0:i1] + st.v[:2, j0:j1, i0:i1])
        zeta = getattr(p.env, "cyc", 1.0) * (cp.gradient(vc, dx, axis=2) - cp.gradient(uc, dx, axis=1)).mean(axis=0)
        zeta = cnd.uniform_filter(zeta, size, mode="nearest")
        ny, nx = zeta.shape
        jj, ii = cp.mgrid[j0:j1, i0:i1]
        x0, y0 = p.world_x0(), p.world_y0()
        X, Y = x0 + (ii + 0.5) * dx, y0 + (jj + 0.5) * dx
        m = 4
        look = ((ii >= m) & (ii < p.rect.nx - m) & (jj >= m) & (jj < p.rect.ny - m)
                & ((X - x) ** 2 + (Y - y) ** 2 <= reach ** 2))
        if prefer_near:
            look &= zeta >= LOW_ZETA
        if not bool(look.any()):
            return None
        j, i = _pick(zeta, X, Y, look, x, y, reach, prefer_near)
        val = float(zeta[j, i])
        return (float(X[j, i]), float(Y[j, i]), val) if val >= LOW_ZETA else None
    return None


def compare_spin(patches, there, here):
    """How strong the near-ground rotation (low_vortex) is within MESO_REACH of ``there`` and within NEAR of ``here``
    ((x, y) ground points), both on the first of ``patches`` that holds the two: (1/s or None, 1/s, LOW_ZETA at least)."""
    for p in patches:
        r = p.to_json()
        if getattr(p, "state", None) is None or not all(r["x0"] <= x <= r["x1"] and r["y0"] <= y <= r["y1"]
                                                        for x, y in (there, here)):
            continue
        a, b = low_vortex([p], *there, MESO_REACH), low_vortex([p], *here, NEAR)
        return (a[2] if a is not None else None), (b[2] if b is not None else LOW_ZETA)
    return None, LOW_ZETA


def meso_near(patches, x: float, y: float, reach: float, prefer_near: bool = False):
    """(x, y, UH) of the strongest 0-3 km updraft helicity (the low-level mesocyclone) within ``reach`` m of
    (x, y), on the first of ``patches`` (finest first) that holds (x, y); None below MESO_UH.  ``prefer_near``: as
    low_vortex's."""
    import cupy as cp
    from cupyx.scipy import ndimage as cnd
    for p in patches:
        st, env = getattr(p, "state", None), p.env
        if st is None:
            continue
        dx = env.grid.dx
        size = max(1, int(round(1500.0 / dx))) | 1
        win = _window(p, x, y, reach, size + 4)
        if win is None:
            continue
        j0, j1, i0, i1 = win
        k3 = max(int(np.searchsorted(env.z_h, 3000.0)), 2)
        u = 0.5 * (st.u[:k3, j0:j1, i0 + 1:i1 + 1] + st.u[:k3, j0:j1, i0:i1])
        v = 0.5 * (st.v[:k3, j0 + 1:j1 + 1, i0:i1] + st.v[:k3, j0:j1, i0:i1])
        zeta = getattr(p.env, "cyc", 1.0) * (cp.gradient(v, dx, axis=2) - cp.gradient(u, dx, axis=1))
        w = cp.maximum(0.5 * (st.w[:k3, j0:j1, i0:i1] + st.w[1:k3 + 1, j0:j1, i0:i1]), 0.0)
        dz = cp.asarray(np.diff(np.asarray(env.z_w))[:k3], dtype=cp.float32)[:, None, None]
        uh = (w * zeta * dz).sum(axis=0)
        # a few km mean: a mesocyclone, not one gust's spin (the finer the grid, the more cells)
        uh = cnd.uniform_filter(uh, size, mode="nearest")
        jj, ii = cp.mgrid[j0:j1, i0:i1]
        x0, y0 = p.world_x0(), p.world_y0()
        X, Y = x0 + (ii + 0.5) * dx, y0 + (jj + 0.5) * dx
        m = 4
        look = ((ii >= m) & (ii < p.rect.nx - m) & (jj >= m) & (jj < p.rect.ny - m)
                & ((X - x) ** 2 + (Y - y) ** 2 <= reach ** 2))
        if prefer_near:
            look &= uh >= MESO_UH
        if not bool(look.any()):
            return None
        j, i = _pick(uh, X, Y, look, x, y, reach, prefer_near)
        val = float(uh[j, i])
        return (float(X[j, i]), float(Y[j, i]), val) if val >= MESO_UH else None
    return None


def _levels_frac(z: np.ndarray, heights) -> np.ndarray:
    h = np.asarray(heights, np.float64)
    return np.interp(z, h, np.arange(len(h), dtype=np.float64))


def winds(patches, X, Y, Z, motion):
    """Ground-relative u, v, w (m/s) at ground points X, Y and heights Z (m above the ground's level surface):
    from the first of ``patches`` (finest first) that holds each point; NaN where none does."""
    import cupy as cp
    from cupyx.scipy import ndimage as cnd
    n = len(X)
    out = np.full((3, n), np.nan)
    left = np.ones(n, bool)
    for p in patches:
        if not left.any():
            break
        st, env = p.state, p.env
        dx = env.grid.dx
        gi = (X - p.world_x0()) / dx
        gj = (Y - p.world_y0()) / dx
        ny, nx = p.rect.ny, p.rect.nx
        sel = left & (gi >= 1.0) & (gi <= nx - 1.0) & (gj >= 1.0) & (gj <= ny - 1.0)
        if not sel.any():
            continue
        # one upload and one download a grid: mass-level k, w-level k, j, i (u on x faces, v on y faces)
        c = cp.asarray(np.stack([_levels_frac(Z[sel], env.z_h), _levels_frac(Z[sel], env.z_w), gj[sel], gi[sel]]),
                       dtype=cp.float32)
        km, kw, j, i = c[0], c[1], c[2], c[3]
        u = cnd.map_coordinates(st.u, cp.stack([km, j - 0.5, i]), order=1, mode="nearest")
        v = cnd.map_coordinates(st.v, cp.stack([km, j, i - 0.5]), order=1, mode="nearest")
        w = cnd.map_coordinates(st.w, cp.stack([kw, j - 0.5, i - 0.5]), order=1, mode="nearest")
        got = cp.asnumpy(cp.stack([u, v, w]))
        out[0, sel] = got[0] + motion[0]
        out[1, sel] = got[1] + motion[1]
        out[2, sel] = got[2]
        left &= ~sel
    return out
