"""A model run: ArWen engine + storm starts + radars + frames + Level II.

Everything that touches the GPU happens on the run's own thread; the web
server talks to it through a command queue and reads finished frames and
Level II files, which are plain bytes.
"""
from __future__ import annotations

import collections
import datetime as dt
import json
import logging
import math
import os
import queue
import random
import sys
import threading
import time
import traceback
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import PROJECT, geo, level2, products, radar as rd, sounding as snd, synoptic as syn
from . import microtweaks
from . import dryline as dl

microtweaks.install()                   # Thompson's rain evaporation scaled (the cold-pool fix), before any kernel compiles
from .boundaries import (AirMasses, Boundary, WarmSectorTexture, boundary_from_json, hot_spots, join_at_lows,
                         signed_distance,
                         low_motion)
from .environment import Environment, GRID_PRESETS, PhysicsOptions
from .forcing import StormStart
from .patch import Rect

log = logging.getLogger(__name__)

OUTPUT = PROJECT / "output"

DEFAULT_SETTINGS = {
    "sounding": {"file": "data/soundings/OUN 1999-05-03 2350Z classic Plains outbreak.txt"},
    "grid": "1km",
    # real ground friction: bulk drag on the lowest level over the land cover's own roughness (forest,
    # towns, crops, grass, water: landcover.Z0; "roughness": "uniform" uses z0 everywhere); no Coriolis
    # ArWen's best suite, Thompson + YSU + MM5 + Noah + RRTMG (the user's default, 2026-11-01; was the built-in core
    # with Thompson aerosol-aware); without its Thompson tables or on the CPU backend a run takes the built-in core
    # Coriolis on and the steady environment on (the user's defaults, 2026-11-03)
    "physics": {"coriolis": True, "surface_drag": True, "roughness": "landcover", "z0": 0.1, "mp_physics": 28,
                "suite": "thompson-mp8-ysu-mm5-noah-rrtmg-legacy-v1", "les": False, "weno_scalars": False, "soil_moisture": 0.25,
                "vegetation": 50.0, "rain_evap": microtweaks.RAIN_EVAP},   # x Thompson's rain evaporation (1 = WRF's own)
    "map": {"lat0": 35.2, "lon0": -97.6},
    "start_time": "1999-05-03T21:30:00Z",
    "speed_limit": 0.0,
    "frame_interval": 60.0,
    "radars": [{"icao": "KTLX", "vcp": 212, "sails": 1, "dealias": True, "volume_min": 2.5, "floor": -5.0, "noise": True,
                "export": True}],
    # every radar: hooks joined to their tips and the echo sharpened (radar.connect_hooks, sharpen_echo)
    "radar_refine": True,
    # "rm", "lm", "mean", "none", [umove, vmove] (m/s), or "follow": from Bunkers right, then the
    # storms' measured motion, checked every grid_follow_min
    "grid_motion": "rm",
    "grid_follow_min": 10.0,
    # storm-following refinement nests (nest.py): up to "max" grids "ratio" x finer (2-4; 0 = none), "size_km"
    # a side, each on one of the strongest storms, two-way (the parent carries what the nest resolves)
    # "inner_ratio": a second level inside each nest, "inner_km" a side, on its low-level mesocyclone (UH03)
    "refine": {"ratio": 0, "size_km": 40.0, "max": 1, "inner_ratio": 0, "inner_km": 16.0},
    # large-scale ascent during the run (largescale.py): peak w_cms cm/s at half of top_km, 0 = none; single-sounding
    # runs only (the synoptic / ERA5 / HRRR weather brings its own)
    "large_scale": {"w_cms": 0.0, "top_km": 10.0},
    # unlimited: patches grow, shift and merge around every storm, each at most max_km a side (0: no
    # limit); fixed: one size_km square that shifts with its storms but never grows, so the GPU
    # memory a run takes is known from the start
    "domain": {"mode": "unlimited", "size_km": 160.0, "max_km": 0.0, "storm_patches": True},
    "storms": [],
    # nudger cells sent at the strongest storm during the run (interactions.py): at at_min, a cell
    # moving with ``motion`` that meets its updraft lead_min later, aim_km ahead (+) or behind (-) it
    "nudgers": [],
    "zones": [],
    "boundaries": [],
    # where boundaries meet (a surface low): moves with its fronts, or at a set speed / heading
    "low": {"auto": True, "speed": 10.0, "heading": 45.0},
    # OutbreakLab mode: storms form on their own -- at random in the open warm sector of a square
    # area around the map centre (per 100,000 km2 per hour), and along the fronts at their own
    # rates -- each started as a cluster of updraft pushes; ArWen, with the microphysics and
    # physics chosen in Setup, decides what becomes of them
    # every storm that starts on its own (warm sector, fronts, initiation areas) gets its own size,
    # push and motion; with the outbreak on, also satellite towers ("towers") and 0-3 later cells sent into it ("mergers");
    # "texture" scales the open warm sector's small variations (boundaries.WarmSectorTexture, 0 = none)
    "auto_storms": {"on": False, "rate": 1.2, "area_km": 400.0, "start_min": 15.0, "end_min": 270.0,
                    "push": 10.0, "radius_km": 12.0, "towers": True, "mergers": True, "texture": 1.0},
    # synoptic mode (synoptic.py): the whole country's weather is simulated -- troughs, cyclones, fronts,
    # drylines, moisture return, the cap, the diurnal cycle and the low-level jet -- instead of one sounding;
    # storms form where it makes them, inside a square of area_km around the map centre, at most max_storms
    # at a time; "scenario" picks the day (synoptic.SCENARIOS) with its cyclone peak_h hours after the start
    "synoptic": dict(syn.DEFAULTS),
    # hurricane mode (hurricane.py): the sea under the run -- a procedural SST map (seed, offset C), the sea's
    # drag, evaporation and heat, a mixed-layer cold wake (mld m) -- in a fixed domain_km x domain_km_y domain on
    # the cyclone; "core_pushes": updraft pushes near the core every push_every_min until push_until_kt
    # (genesis sooner); "nest_dx" (m, 0 off) / "nest_km": a finer box kept on each cyclone (eyenest.py);
    # "cyclones": the surface lows (seed vortices) placed for the next run
    "hurricane": {"on": False, "sst_seed": 1, "sst_offset": 0.0, "wake": True, "mld": 50.0, "domain_km": 900.0,
                  "domain_km_y": 900.0,
                  "core_pushes": True, "push_every_min": 10.0, "push_until_kt": 64.0, "ambient": 0.3,
                  "nest_dx": 0.0, "nest_km": 250.0},
    "cyclones": [],
    # winter mode (winter.py): snow on the ground and visibility, and with kind "lake" a warm lake under the run --
    # "ideal" (length_km x width_km, lying along ``angle``, the wind from) or the land cover's "real" water; the
    # domain one square of domain_km at the map centre, fixed to the ground
    "winter": {"on": False, "kind": "lake", "lake": "ideal", "lake_c": 5.0, "length_km": 160.0, "width_km": 60.0,
               "angle": 270.0, "snowpack_cm": 5.0, "snowfall": 2.5, "domain_km": 240.0},
    # wildfires (fire.py): "ignitions" [{x, y (ground m), at_min}], curing % (how dead the grass is), its heat into
    # the model's air, embers thrown ahead, fire in the conifers' crowns (off), and "fuel": one of Anderson's 13
    # everywhere, or 0 for the land cover's
    "fire": {"on": False, "curing": 95.0, "heat": True, "spotting": True, "crown": False, "fuel": 0, "ignitions": []},
    # overlap_nests: a level's nests stepped together on the GPU, each on its own CUDA stream (nest.py, experimental)
    "engine": {"steady_environment": True, "overlap_nests": False},
    # auto tornado zoom (_auto_zoom_step): off; when on, a tornado zoom of ``detail`` (a box size_km a side, or the
    # detail's usual box; the vortex core as core / core_dx / core_km) goes by itself onto a storm whose tornadogenesis
    # looks imminent, and is taken off again once its rotation has been gone release_min minutes
    # a speed target (speedgov.py): the run capped at ``speed`` x real time, the grid "auto" picked for it at launch,
    # and the tornado zooms' detail and number kept at what that speed allows (``max_detail``, ``max_zooms`` at most);
    # ``storms``: how many storms' patches the auto grid plans for (0: the synoptic max storms, else 6)
    "speed_target": {"on": False, "speed": 1.0, "storms": 0, "max_detail": "ultra", "min_detail": "medium",
                     "max_zooms": 4, "regrid": True},
    # real-time chase (dynamic time scaling): the speed target at 1x, held as close to real time as the card allows
    # (speedgov.SpeedGovernor.set_realtime), and the pacer making up a short dip (up to RT_CATCHUP s of model time)
    # by running a little over 1x until the model's clock is back with the wall clock; chase mode's car always drives
    # in real time.  ``paced`` (storm-paced, stormpace.py): the run capped at ``fast`` x while nothing much is happening,
    # slowing as the storms mature, at 1x just before tornadogenesis (the speed target still budgets for 1x)
    "realtime_chase": {"on": False, "paced": False, "fast": 16.0},
    # the run-ahead buffer while chase mode is open (runahead.py): the model up to ``lead`` s of wall time ahead
    "run_ahead": {"on": True, "lead": 30.0},
    # this PC's own chase page open and driving (it says so on its /api/state poll, server.py): the speed target plans
    # for only ``share`` of each step's time, the rest left idle for the page's WebGL on the same card (speedgov.py)
    "host_page": {"on": True, "share": 0.85},
    # GPU usage (3.4.6, engine.GPU_MODES): ``max`` on, the run may fill up to 86 % of the card (88 % of what is free)
    # instead of 72 % (75 %) -- but only while this PC's own chase page is not open; with it open, balanced as before
    "gpu": {"max": True},
    "auto_zoom": {"on": False, "detail": "ultra", "size_km": None, "core": False, "core_dx": None, "core_km": 0.8,
                  "sensitivity": "normal", "release_min": 8.0, "max": 1, "build": True, "build_from": "medium"},
    # a chase replay (chaserec.py): the run saved for chase mode as it goes -- every grid every ``every`` s of model
    # time, the tornado zoom's every ``fine_every`` s -- to be driven afterwards at any speed with no model running.
    # The run itself is then never paced to the wall clock (no real-time chase, no speed cap): it takes as long as
    # the grid and the zoom take.  ``auto_zoom``: the auto tornado zoom switched on with it
    "chase_record": {"on": False, "every": 30.0, "fine_every": 5.0, "fine_dx": 150.0, "auto_zoom": True},
}
KT = 0.514444
CYCLONE_EVERY = 60.0        # s of model time between cyclone fixes (hurricane mode)
EYEWALL_NO_TORNADO = 80000.0   # m from a cyclone's centre (or 4 x its radius of maximum wind) with no tornado detection
# QLCS tornadoes (Simulation._tornado_ok): a circulation in a line of storms -- QLCS_UPDRAFTS live deep updrafts within
# QLCS_REACH m, the nearest (within 15 km) followed QLCS_MIN_AGE s -- may be a tornado though no updraft there has
# lived radar.TORNADO_MIN_AGE
QLCS_UPDRAFTS = 3
QLCS_REACH = 40000.0
QLCS_MIN_AGE = 600.0

SYN_CI_EVERY = 300.0       # s of model time between synoptic storm-initiation draws
SYN_FRONTS_EVERY = 900.0
SYN_LINE_SPACING = (15000.0, 22000.0)   # m between the cells of a squall line the simulated weather fires   # s between analyses of the simulated fronts (latching, squall lines, the map)


# test hook: ARHTMODELVIEWER_DEBUG_GPU_FAULT_AT=<model s> makes the run trigger a real CUDA
# illegal-address fault then (tests the restart path); never set in normal use
_DEBUG_FAULT_AT = (float(__import__("os").environ["ARHTMODELVIEWER_DEBUG_GPU_FAULT_AT"])
                   if __import__("os").environ.get("ARHTMODELVIEWER_DEBUG_GPU_FAULT_AT") else None)
_DEBUG_TIMING = bool(__import__("os").environ.get("ARHTMODELVIEWER_DEBUG_TIMING"))
# model times (s, comma separated) at which the run asks for more GPU memory than any card has: Engine.recover_memory
_DEBUG_OOM_AT = (sorted(float(v) for v in __import__("os").environ["ARHTMODELVIEWER_DEBUG_OOM_AT"].split(","))
                 if __import__("os").environ.get("ARHTMODELVIEWER_DEBUG_OOM_AT") else None)


def _debug_gpu_fault():
    if "arhtmodelviewer.metal.rt" in sys.modules:           # (a Mac: as if the GPU had given up, told to another thread)
        sys.modules["arhtmodelviewer.metal.rt"].GAVE_UP = "the GPU gave up on a batch of kernels: a test"
        return
    import cupy as cp
    k = cp.RawKernel('extern "C" __global__ void bad(float* p) { p[(long long)1 << 40] = 1.0f; }', "bad")
    a = cp.zeros(1, cp.float32)
    k((1,), (1,), (a,))
    cp.cuda.Device().synchronize()


# s of model time between updates of the run-max swaths (storm tracks, wind swaths), whatever the
# map's frame interval: ~200 m of a storm's travel, under a grid cell at every grid
SWATH_EVERY = 10.0
# s of model time between rebuilds of the radars' 3-D fields (reflectivity, dual-pol, debris): a WSR-88D's
# lowest sweep takes 20-30 s anyway, and a storm moves ~300 m in 20 s; at 10 s the rebuild cost ~12 % of a run
RADAR_FIELDS_EVERY = 20.0
# real-time chase: s of model time the run may fall behind the wall clock and still make up (running over 1x until
# it is back); a longer lag (a regrid, a stall) is let go rather than raced through
RT_CATCHUP = 20.0
# squall lines on boundaries (_line_chance / _fire_line): starts every 7-10 km over 60-140 km, at most one
# line per boundary every 30 min; "auto" mode leans linear when the 0-6 km shear across the boundary is
# under ~10 m/s or the storms move off it slower than 4 m/s (Dial et al. 2010)
LINE_SPACING = (7000.0, 10000.0)
LINE_LENGTH = (60000.0, 140000.0)
LINE_EVERY = 1800.0
# The physics trigger (Boundary.trigger = "physics", sim._physics_fire): every TRIGGER_EVERY s, points every
# TRIGGER_STEP m along the boundary's warm side are tested.  The boundary's lift there -- its convergence (the jump in
# air mass's wind across its zone over TRIGGER_SCALE, with its hot spots, bulges and day) times the boundary layer's depth -- gives a
# parcel the Kain-Fritsch trigger's warm kick (Kain 2004: TRIGGER_K (w - TRIGGER_W0)^(1/3) K, w in m/s); the run's
# mixed-layer parcel, warmed and dried by the air mass there and kicked, is lifted through the sounding.  Where its
# CIN is under TRIGGER_CIN and its CAPE over TRIGGER_CAPE the boundary can fire: one storm per test at most, at the
# point with the least CIN (then the most CAPE), with chance TRIGGER_P (so not all at once), never within its storm
# spacing of another storm.  The boundary layer is TRIGGER_ZI deep, or with the day from its morning depth to its
# afternoon one (DIURNAL_BL).
TRIGGER_EVERY = 120.0
TRIGGER_STEP = 6000.0
TRIGGER_K = 4.64
TRIGGER_W0 = 0.02
TRIGGER_CIN = 25.0         # J/kg: what the released updraft's momentum at cloud base still carries it through
TRIGGER_CAPE = 300.0
TRIGGER_P = 0.2           # (so the first storms come at its best spots, one every ~10 min while it can)
TRIGGER_ZI = 1500.0
TRIGGER_AHEAD = (3000.0, 12000.0, 24000.0)  # m past its zone where it is tested: its lift fades away from it
TRIGGER_FADE = 15000.0    # m: (e-folding) -- and its moist wedge deepens, so storms fire where the two balance
TRIGGER_ML = 1000.0       # m: the mixed-layer parcel's depth (a wedge shallower than it dries the parcel)
TRIGGER_TAU = 3600.0      # s: its convergence lifts and deepens the moist layer where it is (Ziegler & Rasmussen 1998):
                          # the wedge there is its depth + the lift x this
TRIGGER_MEMORY = 18000.0  # s: a storm it fired keeps the line round where it fired clear this long (its outflow,
                          # its anvil's shade), even after the storm itself has moved off
TRIGGER_SCALE = 150e3   # m: the width its convergence is averaged over -- the trigger wants the slow, broad ascent a
                        # parametrized model's grid sees (5-20 cm/s at a dryline), not the sharp updraft at the line itself
DIURNAL_BL = (600.0, 2000.0, 15.0, 5.0)     # morning depth, afternoon depth (m), centre and half-width (h) of its pulse
# A dynamic dryline's initiating round (_dryline_round): when its physics trigger first finds the cap broken somewhere
# (CIN under TRIGGER_CIN), towers go up along it at once -- the best spots and the nearly-there ones (CIN under
# ROUND_CIN), at least ROUND_SPACING (or 35 % of its storm spacing) apart, ROUND_MAX at most, over ROUND_SPREAD s (the
# best first) -- each pushed by how far through the cap it is (ROUND_PUSH m/s, weakest .. strongest).  The model decides
# which grow: the weak ones on the edge of the cap mostly die, as most towers on a dryline do; the chaser picks from
# what is left.  Another round only after ROUND_GAP s.  Between the tests (every TRIGGER_EVERY s) its readiness along the
# line (1 at TRIGGER_CIN, 0 at ROUND_CIN_LOOK J/kg of CIN) builds towering cumulus in the sky (dryline.sky_cloud).
ROUND_CIN = 60.0
ROUND_CIN_LOOK = 120.0
ROUND_MAX = 6
ROUND_SPACING = 30000.0
ROUND_SPREAD = 2400.0
ROUND_GAP = 9000.0
ROUND_PUSH = (5.5, 11.0)
ROUND_JITTER = (0.8, 1.15)  # x each tower's margin: no two alike, whatever the sounding
ROUND_FROM = 12.5          # local solar hour: no round before the afternoon's mixing has built the line's convergence
ROUNDS_PER_DAY = 2
SKY_EVERY = 15.0           # s of model time a box's cumulus (dryline_sky) is kept
# The auto tornado zoom (_auto_zoom_step), on the warnings' look at the storms every minute (warnings_auto: each mature
# storm's low-level Vrot, the radar's view of its near-ground rotation): a storm followed AZ_AGE s with a mature updraft
# (AZ_W m/s, x storm_scale for low-CAPE storms) gets the zoom just before its tornadogenesis: its low-level Vrot's trend
# (a straight line fitted to its last AZ_FIT_S s of looks, at least AZ_FIT_N of them, rising at least AZ_MIN_RATE m/s a
# minute with no look in its last AZ_FIT_N dropping more than AZ_DIP) says it reaches the model's tornado strength
# (radar.TVS_VROT, what the run's tornado detection goes on) within the lead time (AZ_LEAD by the sensitivity: Low
# ~2 min, Normal ~4, High ~7) and it is already AZ_MIN_FRAC of the way there; or it is at tornado strength now, or a
# tornado is confirmed under it.  (It used to go on at 8.5 m/s and rising, or at 12 -- the radar-indicated warning's --
# both well before genesis: minutes of zoom on a mesocyclone that was still tightening, or never did.)  The box goes onto the strongest near-ground rotation within AZ_REACH
# of the storm (tornado.low_vortex), the zoom aligning itself from there.  A zoom it placed is taken off once neither its
# own vortex (tornado.FOLLOW_ZETA) nor AZ_KEEP_VROT of rotation near it has been seen for its release time; that storm
# is then left alone AZ_SKIP s (unless it makes a tornado) and nothing new goes on for AZ_COOLDOWN s.  A zoom placed or
# removed by hand wins: it never moves or removes one of yours, and a zoom of its own you remove leaves that storm alone.
AZ_AGE = 900.0
AZ_W = 18.0
AZ_FIT_S = 360.0
AZ_FIT_N = 4
AZ_FIT_S2 = 600.0          # s of looks the levelling-off test (a parabola) is fitted to
AZ_MIN_RATE = 0.2          # m/s a minute
AZ_STEADY = 0.6            # the rise's correlation with time at least (a trend, not noise)
AZ_MIN_FRAC = 0.7
AZ_LEVEL = 0.4             # the parabola's rate now at least this x the line's (not levelling off)
AZ_FAIL = 900.0            # s: a zoom of its own on a storm that has made no tornado by then comes off
AZ_ONTO = 3000.0           # m: a zoom of its own without a vortex this far off its storm's rotation is put back on it
# ... and one following a vortex of its own only when that is very weak and going nowhere (Simulation._az_weak): on every
# search for AZ_WEAK_FOR s in a row under AZ_WEAK_WIND near it, under AZ_WEAK_DP down and not strengthening (its last half
# no more than AZ_WEAK_RISE x its first), no tornado by it, and its storm's own rotation AZ_ONTO or more off and at least
# AZ_WEAK_BETTER x as strong on the same grid.  One look otherwise starts the time again
AZ_WEAK_FOR = 300.0
AZ_WEAK_WIND = 20.0        # m/s (EF0 starts at 29)
AZ_WEAK_DP = 1.0           # hPa
AZ_WEAK_RISE = 1.1
AZ_WEAK_BETTER = 1.5
AZ_KEEP_NEAR = 10000.0     # m: its storm's rotation within this of it keeps it (it was any storm's within 18 km)
AZ_GONE = 180.0            # s: its storm gone from the warnings' looks this long (and no storm track near), it comes off
AZ_TOR_NEAR = 8000.0       # m: a tornado the radar finds this near a zoom is in it (Simulation._zoom_tornado)
AZ_TOR_RECENT = 120.0      # s: the zoom's own grid's tornado this recent: a tornado in it (Simulation._own_tornado)
# twins (Simulation._az_twins): a storm's second vortex -- a tornado the radar finds, or (AZ_TWIN_FRAC of tornado
# strength) its second rotation peak -- AZ_TWIN_SEP or more from its zoom's own and outside its box: both held in one
# box (each AZ_TWIN_MARGIN inside it) if that is at most AZ_TWIN_BOX x the detail's usual box, else a companion zoom on it
AZ_TWIN_SEP = 2500.0
AZ_TWIN_FRAC = 0.8
AZ_TWIN_REACH = 12000.0
AZ_TWIN_BOX = 1.75
AZ_TWIN_MARGIN = 1500.0
AZ_TWIN_MATCH = 3000.0     # m a vortex may move between looks and still be the same one
AZ_TOR_HOLD = 240.0        # s a zoom still counts as on a tornado after one was last seen in it
AZ_OWN_DP = 3.0            # hPa its vortex must be down, with EF0 winds and the vortex core's spin, on its own grid
AZ_LEAD = {"low": 120.0, "normal": 240.0, "high": 420.0}   # s before genesis


def az_genesis_eta(hist, t: float, vrot: float, tvs: float):
    """When a storm's low-level Vrot reaches tornado strength ``tvs`` by its trend (AZ_*): (seconds from now or None,
    its rate m/s a second) from its history ``hist`` [(t, Vrot)] (looks before t) and Vrot now."""
    pts = [(tt, v) for tt, v in hist if tt < t and t - tt <= AZ_FIT_S] + [(t, float(vrot))]
    if len(pts) < AZ_FIT_N:
        return None, 0.0
    ts = np.array([p[0] for p in pts], float)
    vs = np.array([p[1] for p in pts], float)
    tc = ts - ts.mean()
    vc = vs - vs.mean()
    sxx, syy = max((tc * tc).sum(), 1e-9), (vc * vc).sum()
    rate = float((tc * vc).sum() / sxx)
    corr = float((tc * vc).sum() / math.sqrt(sxx * max(syy, 1e-9)))
    if rate * 60.0 < AZ_MIN_RATE or corr < AZ_STEADY:
        return None, rate
    # levelling off (the mesocyclone stalling short of a tornado): a parabola through the last AZ_FIT_S2 s of looks
    # rising much slower now than the line
    lp = [(tt, v) for tt, v in hist if tt < t and t - tt <= AZ_FIT_S2] + [(t, float(vrot))]
    if len(lp) >= 6:
        lt = np.array([p[0] for p in lp], float) - t
        c2, c1, _ = np.polyfit(lt / 60.0, np.array([p[1] for p in lp], float), 2)
        if c1 / 60.0 < AZ_LEVEL * rate:                    # (its slope at now: c1 per minute)
            return None, rate
    now = float(vs.mean() + rate * (t - ts.mean()))      # the line's value now: less noise than the last look
    return max(0.0, (tvs - max(now, float(vrot) - 1.0)) / rate), rate
AZ_REACH = 8000.0
AZ_KEEP_VROT = 7.0
AZ_SKIP = 1800.0
AZ_COOLDOWN = 300.0
AZ_SETTLE = 600.0          # s after placing it: never released this soon
# the auto zoom's build-up (Simulation._az_build): its zooms go on at "build_from" (Medium) when genesis looks near and
# are refined to the detail asked for as the tornado comes -- part way when the storm's low-level rotation is AZ_BUILD_MID
# of tornado strength (the radar's Vrot against radar.TVS_VROT, or the zoom's own near-ground wind against EF0), the
# rest at AZ_BUILD_FINAL or a trend reaching tornado strength within AZ_BUILD_ETA s, at once on a tornado.  The zoom's
# own grid is looked at every tornado.FOLLOW_EVERY (12 s) of model time, the radar every minute
AZ_BUILD_MID = 0.8
AZ_BUILD_FINAL = 0.93
AZ_BUILD_ETA = 45.0
AZ_BUILD_EARLY = 2.0       # x the lead time a zoom that builds up may go on (it is cheap until then)
NEST_SHOW_FROM = 2         # nest cells in from its edge the map draws a nest's own echo from (whole parent cells)
AZ_SAME = 22000.0          # m: a storm with a zoom this near its centre already gets no other (genesis by trend)
AZ_SAME_ROT = 12000.0      # m: ...unless its own rotation is farther than this from every zoom (storms on a dryline
                           # ~15-20 km apart: a zoom on one hid its neighbour's tornado)
AZ_TOR_SEEN = 60.0         # s a tornado the radar finds must have been seen before a zoom goes onto it by itself
MAX_AUTO_ZOOMS = 4         # storms the auto zoom may be on at once (its "max" setting, 1 by default)
LINE_ACROSS = 10.0
LINE_AWAY = 4.0
# storms latching onto boundaries (_latch_step): a deep updraft within LATCH_AHEAD ahead of a boundary (or just
# behind it) gets a low-level push every LATCH_EVERY s on the boundary's convergence zone, a little downstream
# along it, so it rides the boundary and keeps feeding on the backed, sheared inflow there (Markowski et al.
# 1998: most significant tornadoes of VORTEX-95 were within ~10 km of a boundary)
LATCH_AHEAD = 25000.0
LATCH_EVERY = 120.0
LATCH_W = 12.0
# Only established storms latch, close to the boundary: on a synoptic / ERA5 front (a wide zone) every 12 m/s
# updraft near it got pushes, each push's new updraft got its own, and the warm sector filled with small pulse
# cells (54 of a run's 67 storm starts were latches).  An updraft born where a push went (LATCH_CHILD_KM,
# LATCH_CHILD_S after it) is that push's, not a storm of its own, and gets none.
LATCH_W_STORM = 20.0           # m/s: what a storm that latches has
LATCH_AGE = 1200.0             # s it has been followed
LATCH_BEHIND = 10000.0         # m behind the boundary at most (its zone half-width when narrower)
LATCH_CHILD_KM = 10.0
LATCH_CHILD_S = 900.0
AUTOSAVE_EVERY = 120.0          # wall s between the run's state.json saves (_autosave)
# Low-CAPE storms: the storm thresholds (a followed deep updraft 12 m/s, a latching one 20, a tornado under a
# storm followed 25 min, a radar-indicated warning under 20 m/s) were tuned on big days.  A 500-1000 J/kg storm
# resolves at 7-14 m/s on a 1 km grid, so high-shear low-CAPE storms were never followed, never latched and never
# allowed tornadoes.  Each now scales by storm_scale: the w a storm there can reach (STORM_W_GAIN x sqrt(2 CAPE)
# of its inflow CAPE) over 12 m/s, between STORM_W_FLOOR / 12 and 1 (from ~1500 J/kg up: as before).
STORM_W_GAIN = 0.22
STORM_W_FLOOR = 6.5            # m/s
# Storm starts in strong shear: a start's lift is sheared apart before a deep updraft takes over when the 0-6 km
# shear is extreme.  The 27 Apr 2011 Cullman sounding (1600 J/kg, 46 m/s) made no deep storm from an 8 m/s,
# 10 km, 25 min start and a 60-70 min right-moving supercell from 14 m/s, 14 km, 45 min.  From START_SHEAR[0] to
# START_SHEAR[1] of 0-6 km shear a start ramps up to START_BOOST: x strength, x radius, + s of push.
START_SHEAR = (20.0, 45.0)     # m/s
START_BOOST = (1.75, 1.4, 1200.0)
# storm starts as a cluster of small thermals on a weak mesoscale lift (_thermal_cluster), on grids this fine
# or finer; coarser grids cannot hold a 2-3 km tower and keep one (softened, ragged) push
CLUSTER_DX = 1500.0
CLUSTER_N = (6, 14)               # thermals per 10 km of start radius
THERMAL_R = (800.0, 1600.0)       # m: thermal radius (at least THERMAL_MIN_DX grid cells)
THERMAL_MIN_DX = 2.5
THERMAL_W = (0.5, 0.9)            # x the start's strength
LIFT_W = 0.25                     # the mesoscale lift under them, x the start's strength
NUDGE_TAU = 30.0                  # s: towers / line cells pull w toward their target over half a minute (was 10 s);
                                  # a coarse grid's single storm push keeps 10 s (softer, its storms die young)
THERMAL_TAU = 15.0                # s: a thermal grips harder (a narrow push is fought by its own pressure field)
LIFT_TAU = 120.0
# the storm-scale core under the thermals: one round, upright push CORE_R of the start's radius at CORE_W of its
# strength, grown over the start's ramp.  Without it the thermals (1.6-3.2 km) never organised one wide updraft and
# the low-level mesocyclone never came: on the KLZK North setup at 1 km, 120 min, 0-3 km UH peaked at 207 (the old
# single push 1408), with a 0.7 R / 0.8 W ragged core 657, with this one 1303 (1 km zeta 0.0139, old 0.0125)
CORE_W = 1.0
CORE_R = 1.0
# the storm starts of 1.6 and before (user, 2026-11-01): one round push per storm that jumps to 40 % of its strength
# and widens from half its radius over the ramp, satellite towers on every grid, no ragged shapes or thermals.  Same
# setup, 500 m: near-ground vorticity 0.20 (1.4) vs 0.075 with the thermal clusters.  False = the 10-31 thermal starts
CLASSIC_STARTS = True

FRAME_WALL_ZOOM = 20.0  # s of real time: the longest a running tornado zoom goes without a new map frame
FRAME_SHARE = 0.2       # ... unless those frames would take more than this share of the run's real time
RESTART_CODE = 75
UPDATE_CODE = 76            # the server exits with this to come back on new code (server.py /api/update)
GPU_FAULT_FILE = OUTPUT / "last_gpu_error.json"


def gpu_fault(exc: BaseException) -> bool:
    """A CUDA error that leaves the process's GPU context unusable (illegal
    address, launch failure, ...), as opposed to running out of memory."""
    name = type(exc).__name__
    text = str(exc)
    if name == "MetalError":                # (a Mac's GPU: whatever stopped it, the processor can go on)
        return True
    if (name not in ("CUDARuntimeError", "CUDADriverError") and "cudaError" not in text
            and "CUDA_ERROR" not in text):
        return False
    return not any(k in text for k in ("MemoryAllocation", "OUT_OF_MEMORY", "out of memory"))


def restart_after_gpu_fault(sim, exc: BaseException) -> None:
    """Record the fault for the next server, then (under the supervisor) exit so a
    fresh process -- and a fresh GPU context -- takes over in a few seconds."""
    import os
    text = str(exc).splitlines()[0][:300] if str(exc) else type(exc).__name__
    try:
        GPU_FAULT_FILE.parent.mkdir(parents=True, exist_ok=True)
        GPU_FAULT_FILE.write_text(json.dumps({"time": time.time(), "run_id": sim.run_id, "error": text,
                                              "model_t": getattr(sim.engine, "t", 0.0)}))
    except OSError:
        pass
    if os.environ.get("ARHTMODELVIEWER_SUPERVISED") == "1":
        how = ("SUS-WRF is restarting with the model on the processor, which is slower" if type(exc).__name__ == "MetalError"
               else "The GPU engine is restarting")
        sim.error = (f"GPU error: {text}. {how} (a few seconds); "
                     f"start the run again. Level II files written so far are kept.\n" + (sim.error or ""))
        threading.Timer(3.0, os._exit, args=(RESTART_CODE,)).start()
    else:
        sim.error = (f"GPU error: {text}. Restart SUS-WRF to use the GPU again "
                     f"(close the window and start {'Atmos-WRF-Mac.command' if sys.platform == 'darwin' else 'Atmos-WRF.cmd'}).\n" + (sim.error or ""))


def free_gpu() -> None:
    """Return released arrays to the card (cyclic references hold them until gc)."""
    from .patch import release_freed
    try:
        release_freed()
        import cupy as cp
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass


def gpu_held() -> int:
    """Bytes of GPU memory the viewer's arrays hold now (CuPy's pool, its free blocks too)."""
    try:
        import cupy as cp
        return int(cp.get_default_memory_pool().total_bytes())
    except Exception:
        return 0


def made_sounding(spec: dict) -> bool:
    """A sounding made up here (analytic, tropical, winter or fire weather): its ground is 0 m on purpose."""
    return any(spec.get(k) for k in ("analytic", "tropical", "wild"))


def load_sounding(spec: dict) -> snd.Sounding:
    if spec.get("analytic"):
        a = spec["analytic"]
        s = snd.weisman_klemp(theta_sfc=a.get("theta_sfc", 300.0), qv0=a.get("qv0", 14.0),
                              shear_ms=a.get("shear", 35.0), hodograph=a.get("hodograph", "quarter"))
    elif spec.get("text"):
        s = snd.parse_any(spec["text"], spec.get("title"))
    elif spec.get("wild"):                         # winter mode's and the fire mode's own soundings (winter.sounding)
        from .winter import sounding as wild_sounding
        w = dict(spec["wild"])
        kind = str(w.pop("kind", "lake"))
        s = snd.parse_any(wild_sounding(kind, **{k: float(v) for k, v in w.items()
                                                 if k in ("t_sfc", "wind_kt", "wind_dir", "rh", "lid_km") and v is not None}),
                          spec.get("title") or {"lake": "Lake-effect: Arctic air", "blizzard": "Blizzard", "pyrocu": "Pyrocumulus"}.get(kind, "Hot, dry, windy"))
    elif spec.get("tropical"):
        from .hurricane import tropical_sounding
        tr = {k: float(v) for k, v in (spec["tropical"] or {}).items()
              if k in ("sst", "rh_mid", "steer_kt", "steer_dir", "shear_kt", "shear_from", "trop_c", "instab")}
        s = snd.parse_any(tropical_sounding(**tr), spec.get("title") or
                          f"Tropical (Jordan 1958 mean, SST {tr.get('sst', 29.0):.1f} C)")
    else:
        path = Path(spec.get("file", ""))
        if not path.is_absolute():
            path = PROJECT / path
        s = snd.parse_file(path)
    heat = spec.get("heating") or {}
    if float(heat.get("hours", 0.0) or 0.0) > 0.0:     # first: the afternoon the other changes act on
        s = s.surface_heated(float(heat.get("flux", 300.0)), float(heat["hours"]), float(heat.get("bowen", 1.0)))
    mix = spec.get("mix") or {}
    if mix.get("depth"):
        s = s.mixed(float(mix["depth"]), float(mix.get("heat", 0.0)))
    moist = spec.get("moist") or {}
    if float(moist.get("dtd", 0.0) or 0.0) > 0.0:       # after the mix, which would average it away
        s = s.moistened(float(moist["dtd"]), float(moist.get("depth", 100.0)))
    mid = spec.get("mid_moist") or {}
    if float(mid.get("rh", 0.0) or 0.0) > 0.0:
        s = s.mid_moistened(float(mid["rh"]), float(mid.get("bottom", 750.0)), float(mid.get("top", 450.0)))
    cap = spec.get("cap") or {}
    if abs(float(cap.get("cin", 0.0) or 0.0)) > 0.0:    # after the mix and moisture, which set the parcel
        s = s.capped(abs(float(cap["cin"])), max(float(cap.get("base", 100.0)), float(mix.get("depth") or 0.0)))
    if spec.get("ice_cap", True):
        s = s.ice_capped()
    scale = float(spec.get("wind_scale", 1.0) or 1.0)
    if scale != 1.0:
        s = s.with_wind_scale(scale)
    jet = spec.get("llj") or {}
    if float(jet.get("speed", 0.0) or 0.0) != 0.0:
        s = s.with_low_level_jet(float(jet["speed"]), float(jet.get("height", 750.0)))
    aloft = spec.get("aloft") or {}
    if float(aloft.get("speed", 0.0) or 0.0) != 0.0:
        s = s.with_winds_aloft(float(aloft["speed"]), float(aloft.get("base", 5000.0)), float(aloft.get("full", 9000.0)))
    return s


def _intersect(a, b):
    """Two rectangles (x0, y0, x1, y1) or None (anywhere) intersected."""
    if a is None:
        return b
    if b is None:
        return a
    return max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])


def _within(box, area):
    """Rectangle (x0, y0, x1, y1) ``box`` cut to ``area`` (None: anywhere); empty if x1 <= x0 or y1 <= y0."""
    if area is None:
        return box
    return max(box[0], area[0]), max(box[1], area[1]), min(box[2], area[2]), min(box[3], area[3])


def _epoch_ms(iso: str) -> int:
    t = dt.datetime.fromisoformat(iso.replace("Z", "+00:00"))
    if t.tzinfo is None:
        t = t.replace(tzinfo=dt.timezone.utc)
    return int(t.timestamp() * 1000)


@dataclass
class Zone:
    """Random storm initiation in a rectangle (world m)."""
    x0: float
    y0: float
    x1: float
    y1: float
    rate: float = 3.0            # storms per hour
    t_start: float = 0.0
    t_end: float = 3 * 3600.0
    spacing: float = 30000.0     # keep new storms this far from other starts (m)
    strength: float = 10.0
    seed: int = 1
    id: int = 0

    def to_json(self):
        return dict(self.__dict__)


class HandOverLock:
    """The run's lock (re-entrant) that the run loop hands over: Python's locks are not fair, and the loop holds
    this one for a whole step (seconds with a tornado zoom's nests) then takes it back at once, so a page request
    waiting on it (the 3-D view, the state, the phone remote) could wait through step after step.  Threads that
    have to wait are counted, and the loop lets them in first (hand_over) before its next step."""

    def __init__(self):
        self._lock = threading.RLock()
        self._count = threading.Lock()
        self.waiting = 0
        self.owner = None                 # the thread holding it, and how many times (held_once)
        self.depth = 0

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if self._lock.acquire(blocking=False):
            self._got()
            return True
        if not blocking:
            return False
        with self._count:
            self.waiting += 1
        try:
            ok = self._lock.acquire(True, timeout)
            if ok:
                self._got()
            return ok
        finally:
            with self._count:
                self.waiting -= 1

    def _got(self) -> None:
        me = threading.get_ident()
        if self.owner == me:
            self.depth += 1
        else:
            self.owner, self.depth = me, 1

    def release(self) -> None:
        self.depth -= 1
        if self.depth <= 0:
            self.owner, self.depth = None, 0
        self._lock.release()

    def held_once(self) -> bool:
        """This thread holds it, once (it can be let go and taken back)."""
        return self.owner == threading.get_ident() and self.depth == 1

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()

    def hand_over(self, limit: float = 3.0) -> None:
        """Wait (without the lock) until every thread waiting for it has had it, at most ``limit`` s."""
        t0 = time.perf_counter()
        while self.waiting > 0 and time.perf_counter() - t0 < limit:
            time.sleep(0.001)


@dataclass
class Frame:
    t: float
    epoch_ms: int
    patches: list
    products: dict               # name -> compressed payload
    radars: dict = field(default_factory=dict)   # icao -> {moment: compressed payload}
    size: int = 0
    nests: list = field(default_factory=list)    # where they were (Nests.to_json), for the page's outlines
    zooms: list = field(default_factory=list)    # and the tornado zooms (_frame_zooms)


class _RunStopped(Exception):
    """Cooperative stop at a safe boundary, with normal finalization."""


class Simulation:
    def __init__(self, settings: dict | None = None):
        self.settings = json.loads(json.dumps(DEFAULT_SETTINGS))
        if settings:
            self.settings.update(settings)
        s = self.settings
        self.run_id = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_dir = OUTPUT / "runs" / self.run_id
        self.status = "building"
        self.error = None
        self.cmds: queue.Queue = queue.Queue()
        self.lock = HandOverLock()
        self.frames: list[Frame] = []
        self.frame_bytes = 0
        self._frame_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="frames")    # (one: kept in order)
        self._frame_jobs = collections.deque()        # map frames being packed (_pack_frame)
        self._ef_blob = None                          # the EF swath's packed bytes (the packing thread's)
        self._ef_packed = None                        # ... and the version of it last sent there
        self.max_frame_bytes = int(s.get("max_frame_mb", 1500)) * 1024 * 1024
        self.l2_index: dict[str, list] = {}           # icao -> [(name, size)]
        self._l2_pool = ThreadPoolExecutor(max_workers=2)
        self._l2_pending = 0                          # Level II volumes queued or being written
        self.zones: list[Zone] = []
        self.nudger_plans: list[dict] = []      # scheduled nudgers (settings "nudgers"), each with an id
        self._plans_done: set = set()
        self.boundaries: list[Boundary] = []
        self.pockets = None                     # pockets.SoundingPockets: more soundings eased into the run's
        self.lows = []
        from .efswath import EFSwath
        self.efswath = EFSwath()                 # the tornadoes' EF swath on the fine grids (efswath.py)
        from . import okubo
        self.owswath = okubo.MinSwath()         # the run-min Okubo-Weiss of every grid (okubo.py)
        from . import swaths
        self.tracks = {name: swaths.MaxSwath(name) for name in swaths.NAMES}    # the run-max swaths (swaths.py)
        self.swath_tiles = (0, {})              # (version, {name: tiles}) of the newest map frame, for the placefiles
        self._next_swath = 0.0
        self.uh_peaks: list[dict] = []          # each new run-max 2-5 km UH: value, t, x, y
        if s.get("seed") is None:
            s["seed"] = random.SystemRandom().randrange(1, 2 ** 31)   # a new outbreak every run (kept in settings.json)
        self._rng = random.Random(int(s["seed"]))
        self.cyclones: list[dict] = []          # hurricane mode: the tracked surface lows (_cyclones_step)
        self.winter = None                      # winter mode's snow and visibility (winter.RunWinter)
        self.fire = None                        # the run's fires (fire.RunFire)
        self._cyc_nest_failed = False           # the hurricane nests asked for could not be built (said once)
        self._next_cyclone = 0.0
        self._line_last = {}
        self._trig_next = {}            # boundary id: when its physics trigger is next tested
        self._trig_ml = None            # the run's mixed-layer parcel (theta, qv) for it
        self._dl_queue = []             # a dynamic dryline's towers due to go up: dicts (t, x, y, strength, ...)
        self._az_hist = {}              # auto zoom: storm id -> deque of (t, Vrot) from the warnings' looks
        self._az_zooms = {}             # the auto zoom's own zooms: zoom id -> {storm, born, alive} (model s)
        self.gov = None                 # speedgov.SpeedGovernor while the run has a speed target
        self.place_note = None          # why the last storm placed by hand did not start: {"id", "text"}
        self.chase_page_at = 0.0        # time.monotonic() of this PC's chase page's last poll while open and visible
        self.host_page_at = 0.0         # time.monotonic() of this PC's chase page's last "I'm driving" poll (0: never)
        self._fields_every = RADAR_FIELDS_EVERY   # s of model time between radar field rebuilds (real-time chase trims it)
        self.rt_lag = 0.0               # real-time chase: s of model time the run is behind the wall clock
        self._rt_prev = None            # what real-time chase turned on, to put back when it goes off
        self._pacer = None              # stormpace.StormPace while real-time chase is storm-paced
        self._az_next = 0.0             # nothing new before this model time
        self._az_skip = {}              # storm id -> model time until which it is left alone
        self._az_declined = []          # (x, y, until, storm): zooms of its own you removed (tornado or not: left alone)
        # "storms at once" as you set it: the speed target puts its own allowance in the auto zoom's max, but a
        # tornado on the ground may have a zoom up to yours (it then makes the zooms coarser, never takes one off)
        self._az_user_max = int(((self.settings.get("auto_zoom") or {}).get("max")) or 1)
        from .runahead import Tape
        self.tape = Tape(self)          # the run-ahead buffer's recordings (runahead.py)
        from .chaserec import Recorder
        self.chase_rec = Recorder(self)  # a chase replay's recording (chaserec.py), when settings "chase_record" is on
        cr = self.settings.get("chase_record") or {}
        if cr.get("on"):
            # recorded, not chased live: as fast as the card goes, never held to the wall clock
            self.settings["speed_limit"] = 0.0
            self.settings["realtime_chase"] = dict(self.settings.get("realtime_chase") or {}, on=False)
            self.settings["speed_target"] = dict(self.settings.get("speed_target") or {}, on=False)
            if cr.get("auto_zoom", True):
                self.settings["auto_zoom"] = dict(self.settings.get("auto_zoom") or DEFAULT_SETTINGS["auto_zoom"], on=True)
        self._model0 = 0.0              # the run loop's pacing clock: model0 + wall seconds x the speed cap
        self._disp = None               # (wall, model t) last shown: the display clock never runs past the speed cap
        self._disp_lock = threading.Lock()
        self.wall_start = time.perf_counter()
        self._az_seen = None            # the warnings' look last read
        self._az_status = ""
        self._sky_cache = collections.OrderedDict()   # (box, levels, time) -> its cumulus (dryline_sky)
        self._next_latch = 0.0
        self._latch_sites = []                  # (t, x, y, parent track id) of the latch pushes (_latch_step)
        self.texture = None                     # boundaries.WarmSectorTexture (build)
        self.synoptic = None                    # synoptic.SynopticWorld in synoptic mode (build)
        self.syn_boundaries: list[Boundary] = []   # its fronts and drylines now, as boundaries (latching, lines)
        self._syn_summary = None
        self._syn_next_ci = 0.0
        self._syn_next_fronts = 0.0
        self.syn_progress = None                # (fraction, message) while the weather is being built
        self._mergers: list[dict] = []          # merger cells waiting for their storm (_plan_mergers)
        self.wall_start = None
        self.speed = 0.0
        self.display_radar = None
        self._thread = None
        self._save_thread = None
        self._stop = threading.Event()
        self._pause = threading.Event()
        self.engine = None
        self.env = None
        self.heartbeat = time.time()
        self.radars: list[rd.Radar] = []
        self.dow_since: dict[str, float] = {}     # DOW id -> wall time of its current deployment (_deploy_dow)
        self.tornadoes = rd.TornadoTracker()    # debris balls grow and fade from radar refresh to refresh
        self.tor_paths: dict = {}               # tornado tracks: id -> points (t, x, y, wind, Vrot, CC, EF)
        from .warnings_auto import WarningCenter
        self.warnings = WarningCenter(self)     # SPS / SVR / TOR polygons on the storms (warnings_auto.py)
        from .metars import MetarNet
        self.metars = MetarNet(self)            # METARs at the real ASOS sites around the run (metars.py)
        self._tor_radar: dict = {}              # id -> the radar's latest Vrot / CC at it (_sample_tornadoes)
        self.start_ms = _epoch_ms(s["start_time"])
        m = s["map"]
        self.proj = geo.Lambert(float(m["lat0"]), float(m["lon0"]))
        self._heating_skipped = self._double_heating(s)
        spec = s["sounding"]
        if self._heating_skipped:
            spec = {k: v for k, v in spec.items() if k != "heating"}
        self.sounding = load_sounding(spec)
        # the southern hemisphere: mesocyclones and tornadoes turn clockwise, the cyclonic (tornadic) supercell is
        # Bunkers' left mover; "rm" and the helicities are then about it (sounding.diagnostics), and every rotation
        # check takes the cyclonic sign (env.cyc)
        self.south = self.proj.lat0 < 0.0
        self.diag = snd.diagnostics(self.sounding, south=self.south)

    def _surface_warnings(self) -> list:
        """What does not fit about the sounding's surface height (Sounding.surface_warnings), against the ground at the
        map centre."""
        if self._syn_cfg().get("on") or made_sounding(self.settings.get("sounding") or {}):
            return []
        from .terrain import dem_height
        ground = float(dem_height(self.proj.lat0, self.proj.lon0))
        return [f"the sounding: {w}" for w in self.sounding.surface_warnings(ground or None)]

    @staticmethod
    def _double_heating(s: dict) -> bool:
        """The sounding's "Surface heating" would heat the ground twice: a physics suite with a land surface heats
        it itself as the run goes, and without the steady environment nothing takes that back -- the pre-heated
        boundary layer kept warming and the whole domain fired (suspected by the user, 2026-11-03).  With the
        steady environment the suite's heating of each cell is cancelled (Engine._suite_weights), so the
        pre-heating is the only heating and stays."""
        if not float(((s.get("sounding") or {}).get("heating") or {}).get("hours", 0.0) or 0.0) > 0.0:
            return False
        sid = (s.get("physics") or {}).get("suite")
        if not sid or (s.get("engine") or {}).get("steady_environment", False):
            return False
        try:
            from .environment import physics_suites
            suite = next((x for x in physics_suites() if x["id"] == sid), None)
        except Exception:
            return False
        return bool(suite and suite.get("surface"))

    # ------------------------------------------------------------ build
    def build(self) -> None:
        from .engine import SPIN_UP_GROUND_MIN, Engine, EngineOptions
        s = self.settings
        st_cfg = s.get("speed_target") or {}
        if s.get("grid") == "auto":
            # the grid for the speed target (speedgov.plan_base): the finest predicted to keep up with room for zooms
            from . import speedgov
            tgt = float(st_cfg.get("speed") or 0.0) if st_cfg.get("on") else 0.0
            tgt = tgt or float(s.get("speed_limit") or 0.0) or 1.0
            name, sp, table, k, why = speedgov.plan_base(tgt, s, GRID_PRESETS)
            s["grid_auto"] = {"grid": name, "speed": round(sp, 2), "target": tgt, "k": k, "planned_for": why}
            auto_note = (f"grid auto for {tgt:g}x: {name} (predicted {sp:.1f}x for {why} on this card"
                         f"{'' if speedgov.known_k()[0] else ', a first guess until this card has been measured'}; "
                         + ", ".join(f"{n} {v:.1f}x" for n, v in table) + ")")
            grid = GRID_PRESETS[name]
        else:
            auto_note = None
            grid = GRID_PRESETS[s["grid"]] if s["grid"] in GRID_PRESETS else GRID_PRESETS["1km"]
        ph = s.get("physics", {})
        self.notes = []
        rc = s.get("recentred_from")
        if rc:
            self.notes.append(f"the map was centred on the storms ({s['map']['lat0']:.2f}, {s['map']['lon0']:.2f}; it was "
                              f"{float(rc[0]):.2f}, {float(rc[1]):.2f}): the model's Lambert grid is north-up only near "
                              "its centre, and storms thousands of km off ran turned from true north")
        from . import backend as _backend
        if _backend.note():
            self.notes.append(_backend.note())
        microtweaks.set_scale(ph.get("rain_evap"))
        if self._heating_skipped:
            self.notes.append("the sounding's Surface heating is not used: the physics suite's land surface heats the "
                              "ground itself as the run goes (turn on the steady environment to keep the pre-heating "
                              "instead)")
        hc = self._hurricane()
        lat = self.proj.lat0
        if hc.get("on"):
            if ph.get("suite"):
                self.notes.append("hurricane mode runs the built-in core (its own sea surface fluxes): the physics "
                                  "suite is not used")
                ph = {**ph, "suite": ""}
            if s.get("cyclones"):                 # the f-plane at the first surface low
                lat = float(self.proj.inv(float(s["cyclones"][0]["x"]), float(s["cyclones"][0]["y"]))[0])
            if not ph.get("coriolis", False):
                self.notes.append("hurricane mode without Coriolis: a surface low has nothing to spin it up "
                                  "(turn Coriolis on, Physics tab)")
        wc = self._winter_cfg(hc)
        if wc.get("on") and wc["kind"] == "lake" and ph.get("suite"):
            self.notes.append("winter mode's lake runs the built-in core (its own lake surface fluxes): the physics "
                              "suite is not used")
            ph = {**ph, "suite": ""}
        phys = PhysicsOptions(latitude=lat, coriolis=ph.get("coriolis", False),
                              surface_drag=ph.get("surface_drag", True), z0=float(ph.get("z0", 0.1)),
                              mp_physics=self._microphysics(ph), suite=self._suite(ph), les=bool(ph.get("les")),
                              weno_scalars=bool(ph.get("weno_scalars")),
                              soil_moisture=float(ph.get("soil_moisture", 0.25)),
                              vegetation=float(ph.get("vegetation", 50.0)))
        # the environment's winds on the model's grid at the storm area (_storm_lon); synoptic runs (the simulated
        # atmosphere, HRRR) make their winds on the grid themselves
        self._turn_lon = None if self._syn_cfg().get("on") else self._storm_lon()
        # the model grid moves with the storms (CM1 umove/vmove); everything shown stays ground-relative
        follow = s.get("grid_motion", "rm") == "follow"
        motion = self._motion("rm" if follow else s.get("grid_motion", "rm"))
        if wc.get("on"):                         # the snow on the ground stays where it fell
            follow, motion = False, (0.0, 0.0)
        dom = s.get("domain") or {}
        # a fixed-size domain kept still: the grid stays on the ground too, only the nests follow the storms
        still = dom.get("mode") == "fixed" and bool(dom.get("still")) and not (hc.get("on") or wc.get("on"))
        if still:
            follow, motion = False, (0.0, 0.0)
        self.ground_fixed = False                # a physics suite holds the grid to the ground
        self._domain_motion = None
        mp = phys.mp_physics
        if phys.suite:
            from .environment import physics_suites
            suite = next((x for x in physics_suites() if x["id"] == phys.suite), None)
            if suite is None:
                raise ValueError(f"unknown ArWen physics suite {phys.suite!r}")
            mp = suite["mp_physics"]
            if suite["surface"] and (motion[0] or motion[1]):
                # the domain moves with it instead (Engine.domain_motion), or follows its storms (None)
                self._domain_motion = None if follow else motion
                # ArWen's surface layer and PBL see the model wind: on a moving grid that is
                # not the wind over the ground, so suites with surface physics stay fixed to it
                motion = (0.0, 0.0)
                follow = False
                self.ground_fixed = True
                self.notes.append("the grid is fixed to the ground: the suite's surface layer needs ground-relative winds")
        if microtweaks.describe(mp):
            self.notes.append(microtweaks.describe(mp))
        tr = s.get("terrain") or {}
        self.terrain_on = bool(tr.get("on"))
        if self.terrain_on and (hc.get("on") or self._syn_cfg().get("on")):
            self.terrain_on = False
            self.notes.append("terrain is not used in hurricane or synoptic runs yet: the ground is flat")
        if self.terrain_on and (motion[0] or motion[1]) and not self.ground_fixed:
            # the ground cannot slide under a moving grid: the domain moves over it in steps instead
            self._domain_motion = None if follow else motion
            motion = (0.0, 0.0)
            follow = False
            self.ground_fixed = True
            self.notes.append("the grid is fixed to the ground: the terrain stays put under it")
        start = level2.utc(self.start_ms)
        if level2.l2_shift_ms(self.start_ms):
            self.notes.append(f"Level II files are dated {level2.utc(self.start_ms + level2.l2_shift_ms(self.start_ms)):%Y} "
                              "(Level II cannot hold a date before 1970; the calendar repeats every 28 years, so the "
                              "weekday and every clock time are right, and GR2Analyst's polling shows them as now)")
        h = self._syn_cfg().get("hrrr") or {}
        if self._syn_cfg().get("on") and self._syn_cfg().get("source") == "hrrr" and h.get("cycle"):
            # the run starts at the HRRR hour it begins from
            cyc = dt.datetime.fromisoformat(str(h["cycle"]).replace("Z", "+00:00"))
            cyc = cyc if cyc.tzinfo else cyc.replace(tzinfo=dt.timezone.utc)
            start = cyc + dt.timedelta(hours=int(h.get("start_fh", 0)))
            self.start_ms = int(start.timestamp() * 1000)
            s["start_time"] = start.strftime("%Y-%m-%dT%H:%M:%SZ")
        if self._syn_cfg().get("on"):
            self._checkpoint()
            self._build_synoptic(start)
            if not self.ground_fixed and not still:   # from the simulated centre column, not the library sounding
                motion = self._motion("rm" if follow else s.get("grid_motion", "rm"))
        if not follow and not self.ground_fixed:
            # a domain at its size limit rides the set motion with the grid instead of chasing updrafts
            # (left splits and far-off cells dragged it away from the right movers)
            self._domain_motion = motion
        grid_snd = self.sounding
        if self._turn_lon is not None and abs(float(self.proj.north_angle(self._turn_lon))) > 0.05:
            import dataclasses
            gu, gv = self.proj.to_grid(np.asarray(self.sounding.u), np.asarray(self.sounding.v), self._turn_lon)
            grid_snd = dataclasses.replace(self.sounding, u=np.asarray(gu), v=np.asarray(gv))
            if abs(float(self.proj.north_angle(self._turn_lon))) >= 0.5:
                self.notes.append(f"the sounding's winds are turned {float(self.proj.north_angle(self._turn_lon)):+.1f} deg "
                                  f"onto the map's grid at the storms' longitude ({self._turn_lon:.1f}): true north there "
                                  "is that far round from the grid's north")
        self._checkpoint()
        self.env = Environment(grid_snd, grid, phys, motion=motion)
        self.env.cyc = -1.0 if self.south else 1.0
        if self.south:
            self.env.diag = snd.diagnostics(self.env.sounding, south=True)
            self.env.storm_motion = tuple(self.env.diag["rm"])     # the cyclonic (left) mover
            self.notes.append("southern hemisphere: mesocyclones and tornadoes are found turning clockwise, and storm "
                              "motions marked RM are Bunkers' left mover (the cyclonic supercell)")
        self.env.start_time = start
        self._build_pockets(s, hc)
        self.env.latlon = lambda X, Y: self.proj.inv(X, Y)
        self.env.longitude = float(self.proj.lon0)
        if self.terrain_on:
            from .terrain import Terrain
            self.env.terrain = Terrain(tr, self.env.latlon, zero_m=self.sounding.zsfc, ztop=grid.ztop)
            self.notes.append(self.env.terrain.describe())
        self.notes += self._surface_warnings()
        self.env.towns = self._towns()          # what a tornado can hit (radar debris signature)
        from .landcover import load as load_landcover
        self.env.landcover = load_landcover()   # and what grows or stands there (forest, town, crops)
        self._set_roughness(ph)
        self.env.tornado_ok = self._tornado_ok     # only mature, unforced storms make tornadoes (radar.TORNADO_COLD)
        self.env.tornado_near = self._tornado_near
        self.env.tornado_forced = self._tornado_forced  # the only test on grids that resolve their tornadoes
        eo = s.get("engine", {}) or {}
        fixed = dom.get("mode") == "fixed"
        fixed_km = float(dom.get("size_km") or 160.0) if fixed else None
        fixed_km_y = min(max(float(dom.get("size_km_y") or fixed_km), 48.0), 1000.0) if fixed else None
        shape = self._domain_shape(dom) if fixed else None
        if hc.get("on"):                          # one domain on the cyclone, the size the Tropics tab sets
            fixed_km = min(max(float(hc.get("domain_km") or 900.0), 200.0), 2400.0)
            fixed_km_y = min(max(float(hc.get("domain_km_y") or fixed_km), 200.0), 2400.0)
        elif wc.get("on"):                        # one square on the map centre
            fixed, shape = True, None
            fixed_km = fixed_km_y = min(max(float(wc["domain_km"]), 48.0), 800.0)
        max_km = None if fixed else float(dom.get("max_km") or 0.0) or None
        self._checkpoint()
        self._gpu_mode(apply=False)               # the memory limits the new engine sizes its budget from
        # a run for a fire alone: one steady domain round it (the window that fits storms kept resizing on its plume)
        lone_fire = bool((s.get("fire") or {}).get("on")) and not s.get("storms") and dom.get("mode") == "fixed"
        self.engine = Engine(self.env, EngineOptions(
            drift_correction=eo.get("steady_environment", False),
            rim=eo.get("rim", True), manage=True, follow_storms=follow,
            follow_interval=60.0 * max(1.0, float(s.get("grid_follow_min") or 10.0)),
            persistence=float(s.get("persistence", 0.0)), fixed_km=fixed_km, fixed_km_y=fixed_km_y, max_km=max_km,
            domain_shape=None if hc.get("on") else shape,
            refine_ratio=self._refine_ratio(grid), refine_km=float((s.get("refine") or {}).get("size_km") or 40.0),
            refine_max=max(1, int((s.get("refine") or {}).get("max") or 1)),
            storm_patches=bool(dom.get("storm_patches", True)),
            # (a hurricane's domain keeps its one patch on its cyclone)
            fixed_window=not (hc.get("on") or wc.get("on") or lone_fire),
            still=still, still_at=tuple(1000.0 * float(v) for v in (dom.get("at") or (0.0, 0.0))[:2]),
            refine_inner_ratio=self._refine_inner(grid), refine_inner_km=float((s.get("refine") or {}).get("inner_km") or 16.0),
            ls_w_cms=self._large_scale_w(), ls_top_km=float((s.get("large_scale") or {}).get("top_km") or 10.0)))
        self.engine.domain_motion = self._domain_motion
        self.engine.substep_cb = self._ow_add        # the nests' winds into the Okubo-Weiss swath, every sub-step
        self.engine.yield_cb = self._yield_lock      # the page's requests in between the nests' sub-steps
        self.engine.yield_wanted = self._yield_wanted  # (and whether there are any: the overlapped zooms wait for it)
        self.engine.auto_zooms = lambda: self._az_zooms   # (which zooms are the auto zoom's: Engine._merge_zooms)
        self.engine.overlap_nests = bool((s.get("engine") or {}).get("overlap_nests", False))
        if auto_note:
            self.engine.note("speed", auto_note)
        if (s.get("realtime_chase") or {}).get("on"):
            st_cfg = dict(st_cfg, on=True, speed=1.0)        # real-time chase: the speed target at 1x
            s["speed_target"] = st_cfg
            self._rt_prev = {"gov": False, "limit": 0.0}
        if st_cfg.get("on") and float(st_cfg.get("speed") or 0.0) > 0.0:
            self._start_governor(float(st_cfg["speed"]), st_cfg)
            if (s.get("realtime_chase") or {}).get("on"):
                self.gov.set_realtime(True)
                self._set_paced(bool(s["realtime_chase"].get("paced")), s["realtime_chase"].get("fast"))
        # a physics suite: new air takes on the suite's own day (no growth seams); with the steady environment too
        # (it then holds only the wind steady)
        self.engine.opt.follow_environment = bool(self.env.suite and not hc.get("on") and not self._syn_cfg().get("on"))
        self.engine.track_w = lambda x, y: 12.0 * self.storm_scale(x, y)
        if hc.get("on"):
            self._build_ocean(hc)
        elif wc.get("on"):
            from .winter import RunWinter
            self.winter = RunWinter(self, wc)
        fc = {**DEFAULT_SETTINGS["fire"], **(s.get("fire") or {})}
        if fc.get("on"):
            from .fire import RunFire
            self.fire = RunFire(self, fc)
        self._syn_cape = None
        for text in self.notes:
            self.engine.note("physics", text)
        self.engine.note("physics", self._physics_summary())
        from .engine import CELL_BYTES
        if self.engine.fixed:
            n, m = self.engine.fixed, self.engine.fixed_ny
            self.engine.note("patch", f"fixed {n * grid.dx / 1000:.0f} x {m * grid.dx / 1000:.0f} km domain ({n}x{m} "
                                       f"cells, about {n * m * grid.nz * CELL_BYTES / 2**30:.1f} GB of GPU memory): it "
                                       + ("stays still" if still else "follows the storms but never grows"))
        elif self.engine.cap:
            n = self.engine.cap
            self.engine.note("patch", f"patches grow up to {n * grid.dx / 1000:.0f} km ({n}x{n} cells, about "
                                       f"{n * n * grid.nz * CELL_BYTES / 2**30:.1f} GB of GPU memory each), then "
                                       "follow their storms without growing")
        for r in s.get("radars", []):
            self._add_radar(r)
        # air masses first: every patch (the storm starts' too) is built with them
        for b in s.get("boundaries", []) or []:
            try:
                self.boundaries.append(self._new_boundary(b))
            except ValueError as exc:                # (an edited or damaged setup: the run goes on without it)
                self.engine.note("boundary", f"a saved boundary was left out: {exc}")
        if self.synoptic is not None:
            # the simulated atmosphere is the air everywhere: drawn fronts, the warm-sector texture and the
            # hodograph brushes would be a second, conflicting one
            if hasattr(self.synoptic, "dl_boundary"):
                self.engine.note("synoptic", "chase day: the dryline drawn in the Fronts tab (if any) is where the day's "
                                             "dryline starts; the other fronts and hodograph brushes are not used")
            elif self.boundaries or s.get("wind_brushes"):
                self.engine.note("synoptic", "synoptic mode: the drawn fronts and hodograph brushes are not used "
                                             "(the simulated weather makes its own)")
            self.env.airmass = syn.SynopticAirMass(self.synoptic, self.env)
            self.engine.note("synoptic", self.synoptic.scenario_note)
            self.engine.note("synoptic", f"base sounding: the simulated column at the map centre at the start "
                                         f"(MLCAPE {self.diag.get('mlcape') or 0:.0f} J/kg, 0-1 km SRH "
                                         f"{self.diag.get('srh1') or 0:.0f} m2/s2)")
        else:
            self.texture = self._new_texture()
            if self.boundaries:
                self.lows = join_at_lows(self.boundaries, 0.0, self._low_motion())
            self.env.airmass = self._airmasses()
            if self.engine.opt.drift_correction:
                self.engine.spin_up(cancel=self._checkpoint)           # before any patch: the wind the model's mixing keeps
            elif not hc.get("on"):
                # the surface layer the ground's friction mixes, everywhere from the start (no edge seams)
                self.engine.spin_up(SPIN_UP_GROUND_MIN, ground=True, cancel=self._checkpoint)
        for st in s.get("storms", []):
            self._checkpoint()
            self._add_storm(st)
        for c in s.get("cyclones", []) or []:
            if hc.get("on"):
                self._add_cyclone(c)
        if self.winter is not None:
            self.winter.place()
        if self.fire is not None:
            self.fire.place()
        for z in s.get("zones", []):
            self._add_zone(z)
        for n in s.get("nudgers", []) or []:
            self._plan_nudger(n)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "settings.json").write_text(json.dumps(self.settings, indent=1))
        self.status = "ready"

    # Thompson aerosol-aware (28) by default: in side-by-side runs of a classic supercell (OUN 3 May 1999,
    # 1 km, 100 min; docs/PROGRESS.md) it kept the inflow notch clear and the hook a hook, with the strongest
    # low-level mesocyclone; Morrison and P3 filled the notch with forward-flank rain.  It needs its lookup
    # tables (Setup.cmd fetches them); without them a run takes Milbrandt-Yau (9), the best of the
    # schemes that need none.
    MP_FALLBACK = 9

    def _suite(self, ph: dict):
        """The physics suite to run, or None for the built-in core: a suite with Thompson needs its tables, one with
        CAM radiation those of CAM, and suites are untested on the CPU backend of Windows and Linux -- without either,
        the run takes the built-in core (the land-cover friction and Thompson-aerosol, or Milbrandt-Yau without tables)
        and says so.  A Mac runs them all but TEMPO's.  ``ARHTMODELVIEWER_TEST_SUITES=1`` lets every one through, to test it."""
        sid = ph.get("suite") or None
        if not sid:
            return None
        from . import backend
        from .environment import MP_NOT_ON_MAC, physics_suites
        suite = next((x for x in physics_suites() if x["id"] == sid), None)
        why = None
        mac = sys.platform == "darwin"
        if backend.is_cpu() and not mac and not self._test_suites():
            why = "physics suites are not tested on the CPU backend"
        elif mac and suite is not None and suite["mp_physics"] in MP_NOT_ON_MAC and not self._test_suites():
            why = "its microphysics is not available on a Mac"
        elif mac and "cam3" in sid and not self._cam_tables():
            why = "the tables of CAM radiation are not installed (python -m arhtmodelviewer.cam3_mac gets them)"
        elif suite is not None and suite["mp_physics"] in (8, 28) and not self._thompson_tables():
            why = f"its Thompson lookup tables are not installed ({self._get_tables()})"
        if why:
            self.notes.append(f"physics suite {suite['label'] if suite else sid} not used: {why}; "
                              "this run uses the built-in core")
            return None
        if backend.plain_paths():
            from .cpu import hostlib
            hostlib.whole_fields()
        return sid

    @staticmethod
    def _test_suites() -> bool:
        return os.environ.get("ARHTMODELVIEWER_TEST_SUITES", "") not in ("", "0")

    @staticmethod
    def _get_tables() -> str:
        return ("python -m arhtmodelviewer.maketables makes them" if sys.platform == "darwin" else "run Setup.cmd again")

    @staticmethod
    def _thompson_tables() -> bool:
        root = Path(os.environ.get("GPUWM_THOMPSON_TABLE_ROOT", ""))
        return root.is_dir() and any(root.iterdir())

    @staticmethod
    def _cam_tables() -> bool:
        from .cam3_mac import missing
        return not missing()

    def _microphysics(self, ph: dict) -> int:
        mp = int(ph.get("mp_physics", 28) or 28)
        if mp in (8, 28):
            if not self._thompson_tables():
                self.notes.append(f"Thompson's lookup tables are not installed ({self._get_tables()}): "
                                  "this run uses Milbrandt-Yau Double-moment 7-class instead")
                return self.MP_FALLBACK
        from . import backend
        from .environment import MICROPHYSICS, MP_NOT_ON_METAL, mp_not_on_this_mac
        if mp in MP_NOT_ON_METAL and backend.on_metal():
            self.notes.append(f"{MICROPHYSICS[mp]} microphysics cannot run on a Mac's GPU: its main part runs on the processor")
        if sys.platform == "darwin" and mp in mp_not_on_this_mac() and not self._test_suites():
            self.notes.append(f"{MICROPHYSICS[mp]} microphysics is not available on a Mac: "
                              "this run uses Milbrandt-Yau Double-moment 7-class instead")
            return self.MP_FALLBACK
        if mp == 38 and sys.platform == "darwin" and not self._hail_tables():
            self.notes.append("the lookup tables of Thompson Hail/Graupel/Aerosol could not be made (python -m arhtmodelviewer.maketables --hail "
                              "says why): this run uses Milbrandt-Yau Double-moment 7-class instead")
            return self.MP_FALLBACK
        return mp

    def _hail_tables(self) -> bool:
        """Whether a Mac has the tables of mp_physics 38, made here the first time: a minute, 675 MB beside the classic set, which it needs too."""
        import subprocess
        hail = Path(os.environ.get("GPUWM_THOMPSON_HAIL_TABLE_ROOT", "")) / "qr_acr_qg_mp38V1.dat"
        for there, how in ((self._thompson_tables, []), (hail.is_file, ["--hail"])):
            if not there():
                log.info("making the lookup tables of Thompson's microphysics %s: about a minute, once", " ".join(how))
                done = subprocess.run([sys.executable, "-m", "arhtmodelviewer.maketables", *how], cwd=PROJECT, env={**os.environ, "ARHTMODELVIEWER_BACKEND": "cpu"})
                if done.returncode or not there():
                    return False
        return True

    def _tornado_near(self, x: float, y: float) -> bool:
        """Is a tornado followed at the last radar refresh (and found then) within reach of (x, y): its
        circulation found again keeps being a tornado though its outflow dips under radar.TORNADO_COLD."""
        reach = rd.TRACK_REACH + 2000.0
        return any(c.found and math.hypot(c.x - x, c.y - y) <= reach for c in self.tornadoes.items)

    def _refine_ratio(self, grid) -> int:
        """The nests' ratio (0: none): 2-4, and no nest finer than 100 m (the finest grid the model is set up for)."""
        r = int((self.settings.get("refine") or {}).get("ratio") or 0)
        if r < 2:
            return 0
        r = min(r, 4)
        while r >= 2 and grid.dx / r < 99.0:
            r -= 1
        if r < 2:
            self.notes.append(f"no refinement nests: a {grid.label} grid is already the finest the model takes")
            return 0
        self.notes.append(f"refinement nests: {grid.dx / r:.0f} m grids ({r}:1) on the strongest storms")
        return r

    def _large_scale_w(self) -> float:
        """Peak large-scale ascent (cm/s) for the run, 0 in synoptic / ERA5 / HRRR runs (their weather lifts itself)."""
        w = float((self.settings.get("large_scale") or {}).get("w_cms") or 0.0)
        if w <= 0.0:
            return 0.0
        if self._syn_cfg().get("on"):
            self.notes.append("large-scale ascent is off: the simulated weather brings its own")
            return 0.0
        top = float((self.settings.get("large_scale") or {}).get("top_km") or 10.0)
        self.notes.append(f"large-scale ascent: {w:g} cm/s at {top / 2:g} km, the environment lifted all run")
        return min(w, 30.0)

    def _refine_inner(self, grid) -> int:
        """The inner nests' ratio (0: none), inside nests of _refine_ratio: no grid finer than 100 m."""
        rf = self.settings.get("refine") or {}
        r1 = self._refine_ratio_quiet(grid)
        r = min(int(rf.get("inner_ratio") or 0), 4)
        if not r1 or r < 2:
            return 0
        while r >= 2 and grid.dx / r1 / r < 99.0:
            r -= 1
        if r < 2:
            self.notes.append("no inner nests: the nests are already the finest grid the model takes")
            return 0
        self.notes.append(f"inner nests: {grid.dx / r1 / r:.0f} m grids ({r}:1) on the nests' low-level mesocyclones")
        return r

    def _refine_ratio_quiet(self, grid) -> int:
        r = min(int((self.settings.get("refine") or {}).get("ratio") or 0), 4)
        while r >= 2 and grid.dx / r < 99.0:
            r -= 1
        return r if r >= 2 else 0

    def inflow_cape(self, x: float, y: float) -> float:
        """J/kg a storm at (x, y) feeds on: the most of ML and MU CAPE within ~50 km on the weather's last
        initiation fields (synoptic / ERA5 / HRRR runs), else the run's sounding."""
        c = getattr(self, "_syn_cape", None)
        if c is not None:
            X, Y, F = c[:3]
            k = int(np.argmin((X - x) ** 2 + (Y - y) ** 2))
            return float(F.ravel()[k])
        d = self.diag or {}
        return float(max(d.get("mlcape") or 0.0, d.get("mucape") or 0.0))

    def start_boost(self, x: float, y: float) -> float:
        """0..1: how much a storm start at (x, y) is strengthened for the 0-6 km shear there (START_SHEAR), from the
        weather's last initiation fields (synoptic / ERA5 / HRRR runs), else the run's sounding."""
        c = getattr(self, "_syn_cape", None)
        if c is not None and len(c) > 3:
            X, Y, _, SH = c
            sh = float(SH.ravel()[int(np.argmin((X - x) ** 2 + (Y - y) ** 2))])
        else:
            sh = float((self.diag or {}).get("shear6") or 0.0)
        return min(max((sh - START_SHEAR[0]) / (START_SHEAR[1] - START_SHEAR[0]), 0.0), 1.0)

    def _boosted(self, x: float, y: float, strength: float, radius: float, duration: float):
        """(strength, radius, duration) of a storm start at (x, y), raised for strong shear (start_boost)."""
        f = self.start_boost(x, y)
        return (strength * (1.0 + (START_BOOST[0] - 1.0) * f), radius * (1.0 + (START_BOOST[1] - 1.0) * f),
                duration + START_BOOST[2] * f)

    def storm_scale(self, x: float, y: float) -> float:
        """STORM_W_FLOOR / 12 .. 1: how far the storm thresholds come down for the CAPE at (x, y)."""
        w = STORM_W_GAIN * math.sqrt(2.0 * max(self.inflow_cape(x, y), 0.0))
        return min(max(w, STORM_W_FLOOR), 12.0) / 12.0

    def _tornado_forced(self, x: float, y: float) -> bool:
        """Is the air at (x, y) not the model's own: a storm-start push still forcing it, or a hurricane's eyewall
        (its spin and small vortices read as tornadoes but are the hurricane's winds; rainband tornadoes farther out
        stay possible).  The only test a grid that resolves its tornadoes keeps (radar.find_vortex_tornadoes)."""
        eng = self.engine
        if eng is None:
            return False
        for c in self.cyclones:
            if c["active"] and math.hypot(x - c["x"], y - c["y"]) < max(EYEWALL_NO_TORNADO,
                                                                       4.0 * min(c.get("rmw") or 0.0, 60000.0)):
                return True
        t = eng.t
        for s in eng.starts:
            if s.kind in ("nudge", "tendency") and s.t0 <= t <= s.t1:
                sx, sy = s.position(t)
                if math.hypot(x - sx, y - sy) < s.radius + 3000.0:
                    return True
        return False

    def _tornado_ok(self, x: float, y: float) -> bool:
        """May a circulation at (x, y) be a tornado (on a storm-scale grid): nothing forcing the air there
        (_tornado_forced), and a deep updraft followed for radar.TORNADO_MIN_AGE is within 15 km of it."""
        eng = self.engine
        if eng is None:
            return True
        if self._tornado_forced(x, y):
            return False
        t = eng.t
        scale = self.storm_scale(x, y)
        age = rd.TORNADO_MIN_AGE * scale
        live = [tr for tr in eng.tracks.live if t - tr.last[0] <= 180.0]
        near = [tr for tr in live if math.hypot(x - tr.last[1], y - tr.last[2]) <= 15000.0]
        if any(t - tr.born >= age for tr in near):
            return True
        # a QLCS: the mesovortices along a line's leading edge spin up under updrafts that come and go (the
        # tracker re-links them along the line, so none lives TORNADO_MIN_AGE), yet they make tornadoes. A
        # circulation with QLCS_UPDRAFTS live updrafts within QLCS_REACH (a line, not a lone cell), the nearest
        # followed QLCS_MIN_AGE, may be one; the outflow test (radar.TORNADO_COLD) still applies
        line = [tr for tr in live if math.hypot(x - tr.last[1], y - tr.last[2]) <= QLCS_REACH]
        return (len(line) >= QLCS_UPDRAFTS
                and any(t - tr.born >= QLCS_MIN_AGE * scale for tr in near))

    def _set_roughness(self, ph: dict) -> None:
        """Ground friction over the land cover: each column's roughness from what is under it, and the
        reference column's drag from the region's (200 km around the map centre) mean coefficient."""
        env, lc = self.env, self.env.landcover
        if not env.cd or lc is None or (ph.get("roughness") or "landcover") != "landcover":
            return
        env.roughness = lambda X, Y: lc.roughness(*self.proj.inv(X, Y))
        g = np.linspace(-100e3, 100e3, 41)
        X, Y = np.meshgrid(g, g)
        env.cd = float(np.mean(env.drag_coefficient(env.roughness(X, Y).astype(np.float64))))

    def _physics_summary(self) -> str:
        from .environment import MICROPHYSICS
        env = self.env
        mp = MICROPHYSICS.get(int(env.physics.mp_physics), str(env.physics.mp_physics))
        if env.physics.weno_scalars:
            mp += ", WENO moisture"
        if env.physics.suite:
            les = ", LES: its PBL scheme off, 3-D TKE turbulence" if env.physics.les else ""
            return f"ArWen suite {env.physics.suite} (microphysics: {mp}{les})"
        if not env.cd:
            ground = "free-slip ground"
        elif getattr(env, "roughness", None) is not None:
            ground = f"ground friction over the land cover (mean Cd {env.cd:.4f})"
        else:
            ground = f"ground friction (z0 {env.physics.z0:g} m, Cd {env.cd:.4f})"
        return f"built-in core: {mp}, 1.5-order TKE, {ground}"

    # ------------------------------------------------------------ commands
    def command(self, name: str, **kw) -> None:
        self.cmds.put((name, kw))

    # commands that change the run's settings (kept in its settings.json, and what the page offers
    # for the next run)
    SETTINGS_COMMANDS = ("add_radar", "remove_radar", "plan_nudger", "remove_nudger_plan", "add_boundary",
                         "update_boundary", "remove_boundary", "set_auto", "set_low", "speed", "frame_interval",
                         "radar_refine", "grid_motion", "cyclone_nest")

    def _handle(self, name, kw):
        if name == "add_storm":
            self._add_storm(kw)
        elif name == "add_radar":
            self._add_radar(kw)
        elif name == "remove_radar":
            icao = str(kw.get("icao", "")).upper()
            self.radars = [r for r in self.radars if r.icao != icao]
            if self.display_radar == icao:
                self.display_radar = self.radars[-1].icao if self.radars else None
            self.settings["radars"] = [r for r in self.settings.get("radars", []) if r.get("icao", "").upper() != icao]
        elif name == "add_zone":
            self._add_zone(kw)
        elif name == "ignite":
            self._ignite(kw)
        elif name == "add_cyclone":
            self._add_cyclone(kw)
        elif name == "remove_patch":
            self.engine.remove_patch(int(kw.get("id", -1)))
        elif name == "move_patch":
            self.engine.move_patch(int(kw.get("id", -1)), 1000.0 * float(kw["x"]), 1000.0 * float(kw["y"]),
                                   bool(kw.get("lock")))
        elif name == "release_patch":
            self.engine.release_patch(int(kw.get("id", -1)))
        elif name == "move_nest":
            self.engine.move_nest(int(kw.get("id", -1)), 1000.0 * float(kw["x"]), 1000.0 * float(kw["y"]))
        elif name == "add_nest":
            self.engine.add_nest(1000.0 * float(kw["x"]), 1000.0 * float(kw["y"]))
        elif name == "tornado_box":
            self.engine.tornado_box(1000.0 * float(kw["x"]), 1000.0 * float(kw["y"]), float(kw.get("size_km", 5.0)),
                                    str(kw.get("detail") or "high"), core=bool(kw.get("core")),
                                    core_dx=kw.get("core_dx"), core_km=kw.get("core_km"),
                                    snap_km=(float(kw["snap_km"]) if kw.get("snap_km") is not None else None),
                                    add=bool(kw.get("add")), reuse=True)
            if not kw.get("add"):
                self._az_zooms = {}           # (they were all replaced: yours now, the auto zoom leaves it alone)
            if self.gov is not None and self.engine.zooms:   # a zoom put on by hand at a detail: its own ceiling
                self.gov.user_detail(str(kw.get("detail") or "high"), self.engine.zooms[-1].id)
            self._frame_now = True            # the map shows the zoom's grid after this step, not the next frame
            self._time_left = 6               # ARHTMODELVIEWER_DEBUG_TIMING: the next steps' timings in the log
        elif name == "tornado_move":            # a running zoom dragged on the map: moved, not rebuilt (3.4.4)
            zid = int(kw["id"]) if kw.get("id") not in (None, "") else None
            got = self.engine.tornado_move(zid, 1000.0 * float(kw["x"]), 1000.0 * float(kw["y"]),
                                           float(kw.get("snap_km") or 0.0))
            z = next((q for q in self.engine.zooms if zid is None or q.id == zid), None)
            if z is not None:
                self._az_zooms.pop(z.id, None)  # (an auto zoom moved by hand is yours now: left where you put it)
            self._frame_now = True
        elif name == "tornado_detail" and kw.get("detail") == "auto":   # a zoom back to the speed target
            if self.gov is not None and kw.get("id") not in (None, ""):
                self.gov.user_auto(int(kw["id"]))
            self._frame_now = True
        elif name == "tornado_detail":
            zid = int(kw["id"]) if kw.get("id") not in (None, "") else None
            self.engine.tornado_detail(str(kw.get("detail") or "high"), zid)    # one zoom (id), or every one
            if self.gov is not None:              # by hand: that zoom's (or every zoom's) ceiling from now on
                self.gov.user_detail(str(kw.get("detail") or "high"), zid)
            self._frame_now = True
            self._time_left = 6
        elif name == "tornado_outer":           # one zoom's outer boxes by hand: x the next one in (its ceiling)
            zid = int(kw["id"])
            self.engine.tornado_outer(float(kw.get("out") or 2.0), zid, hand=True)
            if self.gov is not None:
                self.gov._fresh()
            self._frame_now = True
            self._time_left = 6
        elif name == "tornado_box_size":        # one zoom's box by hand (its ceiling from now on)
            zid = int(kw["id"])
            got = self.engine.tornado_box_size(float(kw.get("size_km") or 0.0), zid)
            if self.gov is not None:
                self.gov.user_box(zid, got)
            self._frame_now = True
            self._time_left = 6
        elif name == "tornado_core":
            zs = self.engine.zooms
            z = next((q for q in zs if q.id == int(kw["id"])), None) if kw.get("id") is not None else (zs[0] if zs else None)
            if z is None:
                raise ValueError("no tornado zoom for a vortex core")
            if kw.get("on"):                  # one vortex core at a time: off the other zooms first
                for q in zs:
                    if q is not z and q.core is not None:
                        q._core_remove("moved to another zoom")
            z.set_core(bool(kw.get("on")), kw.get("dx"), kw.get("km"))
            self._frame_now = True
        elif name == "cyclone_nest":
            self._cyclone_nests_set(kw)
            self._frame_now = True
        elif name == "tornado_clear":
            zid = int(kw["id"]) if kw.get("id") is not None else None
            gone = list(self._az_zooms) if zid is None else [zid]
            by_hand = kw.get("by") != "speed"
            for k in gone:                    # its own, removed by hand: their storms are left alone
                rec = self._az_zooms.pop(k, None)
                z = next((q for q in self.engine.zooms if q.id == k), None)
                if rec is not None and by_hand and z is not None:   # (even a tornado: not zoomed on again by itself)
                    self._az_declined.append((float(z.x), float(z.y), self.engine.t + AZ_SKIP, rec["storm"]))
                if rec is not None:
                    self._az_skip[rec["storm"]] = self.engine.t + AZ_SKIP
                    self._az_next = self.engine.t + AZ_COOLDOWN
            self.engine.tornado_clear(zid)
            self._frame_now = True
        elif name == "regrid":                # by hand (Domain tab): the run's grid coarser (2) or finer (-2)
            out = self._regrid(int(kw.get("factor", 2)))
            if self.gov is not None:              # (kept: the speed target does not regrid it back)
                self.gov.user_grid(out["dx"])
        elif name == "profile":              # where the run's time goes, for ``seconds`` (profiler.py)
            from .profiler import PROF
            PROF.start(float(kw.get("seconds") or 60.0))
            self.engine.note("speed", f"profiling the run for {PROF.seconds:.0f} s of wall time (it waits for the "
                                      "GPU at each part, so it runs a little slower meanwhile)")
        elif name == "run_ahead":            # the run-ahead buffer in chase mode (runahead.py): {"on", "lead"}
            ra = dict(DEFAULT_SETTINGS["run_ahead"], **(self.settings.get("run_ahead") or {}))
            if kw.get("on") is not None:
                ra["on"] = bool(kw["on"])
            if kw.get("lead") is not None:
                ra["lead"] = min(max(float(kw["lead"]), 5.0), 120.0)
            self.settings["run_ahead"] = ra
            self.engine.note("speed", f"run-ahead buffer in chase mode {'on: up to ' + format(ra['lead'], 'g') + ' s ahead' if ra['on'] else 'off'}")
        elif name == "host_page":            # room left for this PC's own chase page (speedgov.HOST_PAGE_SHARE): {"on", "share"}
            hp = dict(DEFAULT_SETTINGS["host_page"], **(self.settings.get("host_page") or {}))
            if kw.get("on") is not None:
                hp["on"] = bool(kw["on"])
            if kw.get("share") is not None:
                hp["share"] = min(max(float(kw["share"]), 0.6), 1.0)
            self.settings["host_page"] = hp
            self.engine.note("speed", f"room for this PC's chase page {'on: the speed target plans ' + format(hp['share'], '.0%') + ' of each step while it is open' if hp['on'] else 'off'}")
        elif name == "gpu":                  # GPU usage: {"max": bool} (maximum unless this PC's chase page is open)
            g = dict(DEFAULT_SETTINGS["gpu"], **(self.settings.get("gpu") or {}))
            if kw.get("max") is not None:
                g["max"] = bool(kw["max"])
            self.settings["gpu"] = g
            self.engine.note("memory", "GPU usage: " + ("maximum while this PC's chase page is closed" if g["max"]
                                                         else "balanced"))
            self._gpu_mode()
        elif name == "realtime":
            self._set_realtime(bool(kw.get("on")), kw.get("paced"), kw.get("fast"))
        elif name == "speed_target":
            cfg = dict(self.settings.get("speed_target") or DEFAULT_SETTINGS["speed_target"])
            cfg.update({k: v for k, v in kw.items() if k in DEFAULT_SETTINGS["speed_target"]})
            if self._realtime_on() and (not cfg.get("on") or abs(float(cfg.get("speed") or 1.0) - 1.0) > 1e-9):
                self.settings["realtime_chase"] = dict(self.settings.get("realtime_chase") or {}, on=False)
                self._rt_prev, self._pacer = None, None             # (another speed, or none: not real time)
                if self.gov is not None:
                    self.gov.set_realtime(False)
            self.settings["speed_target"] = cfg
            if cfg.get("on") and float(cfg.get("speed") or 0.0) > 0.0:
                if self.gov is None:
                    self._start_governor(float(cfg["speed"]), cfg)
                else:
                    self.gov.target = float(cfg["speed"])
                    self.gov.allow_regrid = bool(cfg.get("regrid", True))
                    from .speedgov import LADDER
                    self.gov.max_detail = cfg.get("max_detail") if cfg.get("max_detail") in LADDER else "ultra"
                    self.settings["speed_limit"] = self.gov.target
                    self._lim_reset = True
                    self.engine.note("speed", f"speed target now {self.gov.target:g}x")
            elif self.gov is not None:
                self.gov = None
                self.engine.note("speed", "speed target off: the grid stays, the zooms stay as they are")
        elif name == "storm_patches" and self.engine is not None and self.engine.opt.fixed_km:
            # a fixed-size domain: one patch or storm patches in its window is set at the run's start
            on = bool(kw.get("on"))
            self.settings.setdefault("domain", {})["storm_patches"] = on
            self.engine.note("patch", "storm-sized patches " + ("on" if on else "off") + " in a fixed-size domain: "
                                      "from the next run (this one keeps " + ("storm patches in its window)" if
                                      self.engine.window_mode else "its one patch)"))
        elif name == "storm_patches":        # storm-sized patches (engine.STORM_*), live
            on = bool(kw.get("on"))
            self.engine.opt.storm_patches = on
            self.engine._size_from_grid()        # (its margins)
            self.settings.setdefault("domain", {})["storm_patches"] = on
            self.engine.note("patch", "storm-sized patches " + ("on: only living storms hold space, patches split "
                                      "when their storms part, trimmed sooner" if on else "off: patches as before"))
        elif name == "overlap_nests":
            on = bool(kw.get("on"))
            self.engine.overlap_nests = on
            self.settings.setdefault("engine", {})["overlap_nests"] = on
            self.engine.note("nest", f"overlapped nests {'on' if on else 'off'}: a level's nests "
                                     f"{'stepped together, each on its own CUDA stream' if on else 'stepped one after another'}")
        elif name == "auto_zoom":
            az = dict(self.settings.get("auto_zoom") or DEFAULT_SETTINGS["auto_zoom"])
            az.update({k: v for k, v in kw.items() if k in DEFAULT_SETTINGS["auto_zoom"]})
            self.settings["auto_zoom"] = az
            if kw.get("max") is not None:
                self._az_user_max = int(kw["max"] or 1)
            self.engine.note("nest", f"auto tornado zoom {'on' if az.get('on') else 'off'}"
                                     f"{' (' + str(az.get('detail')) + ', ' + str(az.get('sensitivity')) + ')' if az.get('on') else ''}")
        elif name == "remove_zone":
            self.zones = [z for z in self.zones if z.id != kw.get("id")]
        elif name == "nudger":
            self._send_nudger(kw)
        elif name == "plan_nudger":
            self._plan_nudger(kw)
        elif name == "remove_nudger_plan":
            self.nudger_plans = [n for n in self.nudger_plans if n["id"] != kw.get("id")]
            self.settings["nudgers"] = [{k: v for k, v in n.items() if k != "id"} for n in self.nudger_plans]
        elif name == "add_boundary":
            self.boundaries.append(self._new_boundary(kw))
            self._apply_boundaries()
        elif name == "update_boundary":
            self._update_boundary(kw)
        elif name == "remove_boundary":
            self.boundaries = [b for b in self.boundaries if b.id != int(kw.get("id", -1))]
            self._apply_boundaries()
        elif name == "set_auto":
            old = float(self._auto().get("texture", 1.0) or 0.0)
            self.settings["auto_storms"] = {**self._auto(), **{
                k: kw[k] for k in DEFAULT_SETTINGS["auto_storms"] if k in kw}}
            if float(self._auto().get("texture", 1.0) or 0.0) != old:
                self.texture = self._new_texture()
                self._apply_boundaries()
        elif name == "set_low":
            self.settings["low"] = {**(self.settings.get("low") or {}),
                                    **{k: kw[k] for k in ("auto", "speed", "heading") if k in kw}}
            self._apply_boundaries()
        elif name == "speed":
            lim = max(0.0, float(kw.get("limit", 0.0) or 0.0))
            self.settings["speed_limit"] = lim
            self._lim_reset = True
            if self._realtime_on() and abs(lim - 1.0) > 1e-9:
                self.settings["realtime_chase"] = dict(self.settings.get("realtime_chase") or {}, on=False)
                self._rt_prev, self._pacer = None, None             # a cap other than 1x: not real time any more
                self.gov.set_realtime(False)
                if lim <= 0.0:
                    self.engine.note("speed", "real-time chase off (the speed cap taken off)")
            elif self._pacer is not None:                         # 1x by hand: held there, not storm-paced
                self.settings["realtime_chase"] = dict(self.settings.get("realtime_chase") or {}, paced=False)
                self._set_paced(False)
            if self.gov is not None:
                if lim > 0.0:
                    self.gov.retarget(lim)        # one control: the cap is the speed target's target
                else:
                    self.engine.note("speed", f"no speed cap: the speed target still budgets the zooms for "
                                              f"{self.gov.target:g}x (set the cap, or the speed target, to change it)")
        elif name == "frame_interval":
            self.settings["frame_interval"] = float(kw.get("seconds", 60.0))
        elif name == "radar_refine":
            self.settings["radar_refine"] = bool(kw.get("on", True))
        elif name == "grid_motion":
            self._set_grid_motion(kw)
        if name in self.SETTINGS_COMMANDS:
            self._save_settings()

    def _save_settings(self) -> None:
        try:
            if self.run_dir.is_dir():
                (self.run_dir / "settings.json").write_text(json.dumps(self.settings, indent=1))
        except OSError:
            log.exception("could not save the run's settings")

    def _set_grid_motion(self, kw):
        """The grid's motion (CM1's umove/vmove) changed during the run: a set motion from now on,
        or following the storms' measured motion every ``follow_min``."""
        eng = self.engine
        spec = kw.get("motion", "rm")
        if isinstance(spec, (list, tuple)):
            spec = [float(spec[0]), float(spec[1])]
            if not all(math.isfinite(v) and abs(v) <= 60.0 for v in spec):
                raise ValueError("umove and vmove must be within 60 m/s")
        elif spec not in ("rm", "lm", "mean", "none", "follow"):
            raise ValueError(f"unknown grid motion {spec!r}")
        every = max(1.0, float(kw.get("follow_min") or self.settings.get("grid_follow_min") or 10.0))
        if eng.opt.still:
            eng.note("grid", "the domain is set to stay still in this run: its grid does not move")
            return
        if self.ground_fixed:
            # the grid stays on the ground (its suite's surface layer needs ground-relative winds): the domain
            # moves at the motion asked for instead, or follows its storms ("follow")
            eng.domain_motion = None if spec == "follow" else self._motion(spec)
            eng.note("grid", "the domain follows its storms" if spec == "follow" else
                     f"the domain moves at {math.hypot(*eng.domain_motion):.1f} m/s ({spec}); the grid stays on the ground")
            self.settings["grid_motion"] = spec
            self.settings["grid_follow_min"] = every
            return
        eng.set_follow(spec == "follow", 60.0 * every)
        eng.domain_motion = None if spec == "follow" else self._motion(spec)
        if spec == "follow":
            eng.note("grid", f"following the storms' measured motion, checked every {every:g} min")
        else:
            eng.set_grid_motion(self._motion(spec), reason="set from the page")
        self.settings["grid_motion"] = spec
        self.settings["grid_follow_min"] = every

    def _motion(self, spec):
        """A motion (m/s) on the model's grid: given as a vector (on the grid already), or the sounding's (its Bunkers
        movers, its 0-6 km mean wind: earth-relative, turned onto the grid at the run's storm area, _grid_turn)."""
        d = self.diag
        if isinstance(spec, (list, tuple)):
            return float(spec[0]), float(spec[1])
        u, v = {"rm": tuple(d["rm"]), "lm": tuple(d["lm"]), "mean": tuple(d["mean6"]),
                "none": (0.0, 0.0)}.get(spec or "rm", tuple(d["rm"]))
        return self._to_grid(u, v)

    # The sounding's winds are earth-relative (from true north); the model's are along its map grid (Lambert
    # conformal), whose north tilts from true north by the convergence, ~0.58 deg per degree of longitude from the
    # map's centre.  Taken as grid winds they turned: a storm area 22 deg west of the centre had every wind turned
    # 13 deg anticlockwise, 70 deg over Japan -- eastward storms went north (the user, 2026-11-09).  So a run's
    # environment (its sounding, the Bunkers movers, the grid's motion) is turned onto the grid at its storm area,
    # as WRF turns earth-relative winds onto its grid (sinalpha / cosalpha).  One angle for the run: the domain
    # moves as one frame, and across a 350 km patch the convergence changes ~2 deg.
    def _storm_lon(self) -> float:
        """Longitude of the run's storm area: its storm starts', cyclones' or nudgers' mean, else the map's centre."""
        s = self.settings
        pts = [(float(q["x"]), float(q["y"])) for k in ("storms", "cyclones", "nudgers") for q in (s.get(k) or [])
               if isinstance(q, dict) and "x" in q and "y" in q]
        if not pts:
            return float(self.proj.lon0)
        x, y = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
        return float(np.ravel(self.proj.inv(np.array([x]), np.array([y]))[1])[0])

    def _to_grid(self, u, v):
        lon = getattr(self, "_turn_lon", None)
        if lon is None:
            return float(u), float(v)
        gu, gv = self.proj.to_grid(float(u), float(v), lon)
        return float(gu), float(gv)

    def _add_storm(self, kw):
        vx, vy = self._motion(kw.get("motion", "rm"))
        kind = kw.get("kind", "nudge")
        x, y = float(kw["x"]), float(kw["y"])
        if kind == "tendency":                    # Flournoy & Rasmussen (2023) tendency nudging: a heat source
            self._add_tendency(kw, x, y, vx, vy)
            return
        wt = float(kw.get("strength", 10.0 if kind == "nudge" else 3.0))
        rh, dur = float(kw.get("radius", 10000.0)), float(kw.get("duration", 900.0))
        if kind == "nudge":                       # strong shear: a stronger, wider, longer push (start_boost)
            bw, br, bd = self._boosted(x, y, wt, rh, dur)
            wt = wt if "strength" in kw else bw
            rh = rh if "radius" in kw else br
            dur = dur if "duration" in kw else bd
        t0 = float(kw.get("t0", self.engine.t if self.engine else 0.0))
        if kind == "nudge" and not kw.get("plain") and not CLASSIC_STARTS:
            ramp = float(kw.get("ramp", min(300.0, 0.4 * dur)))
            self._thermal_cluster(x, y, rh, wt, ramp, dur, vx, vy, "placed", t0=t0)
            return
        self._place_start(StormStart(x=x, y=y, t0=t0, kind=kind, radius=rh, strength=wt, duration=dur, vx=vx, vy=vy,
                                     hand=True))

    def _place_start(self, s) -> None:
        """A storm start placed by hand.  When it cannot start now the page says why (info's "place_note")."""
        eng = self.engine
        if eng.add_start(s) is None:
            why = next((e["text"] for e in reversed(eng.events) if e["kind"] == "domain"), "it does not fit: not started")
        elif s.waiting:
            why = (f"storm start #{s.id} is waiting for GPU memory and starts when there is room. To make room, remove "
                   "a tornado zoom or a patch you do not need (Storms tab)")
        else:
            return
        self.place_note = {"id": s.id, "text": why[0].upper() + why[1:]}

    def _add_tendency(self, kw, x, y, vx, vy):
        """A Flournoy & Rasmussen (2023) heat source riding with the storm motion: S0 (K/s, "strength",
        0.016-0.021 in the paper), Rw ("radius", m), zw ("zc", m AGL), Zw ("depth", half depth m), peaking
        "peak_min" and ending "end_min" minutes after t0 (60 and 80 in the paper)."""
        s0 = float(kw.get("strength") or 0.0)
        if not (0.0 < s0 <= 0.2):                 # absent, or the UI's updraft-push default (10 m/s): not a K/s
            s0 = 0.018
        rw = float(kw.get("radius") or 5000.0)
        zw = float(kw.get("zc") if kw.get("zc") is not None else 3500.0)
        hd = float(kw.get("depth") or 1500.0)
        if not (rw > 0.0):
            rw = 5000.0
        if not (hd > 0.0):
            hd = 1500.0
        peak = max(float(kw.get("peak_min") if kw.get("peak_min") is not None else 60.0), 0.0)
        end = float(kw.get("end_min") if kw.get("end_min") is not None else 80.0)
        if not (end > peak):
            end = peak + 20.0
        t0 = float(kw.get("t0", self.engine.t if self.engine else 0.0))
        s = StormStart(x=x, y=y, t0=t0, kind="tendency", radius=rw, zc=zw, depth=hd, strength=s0,
                       ramp=60.0 * peak, duration=60.0 * end, vx=vx, vy=vy, hand=True)
        self._place_start(s)

    # ------------------------------------------------------------ nudgers
    NUDGER_KEYS = ("at_min", "lead_min", "aim_km", "motion", "strength", "radius_km")

    def _plan_nudger(self, kw: dict) -> None:
        """Schedule a nudger at the strongest storm (settings "nudgers")."""
        n = {k: kw[k] for k in self.NUDGER_KEYS if k in kw}
        n.setdefault("at_min", (self.engine.t if self.engine else 0.0) / 60.0)
        n["id"] = 1 + max([q["id"] for q in self.nudger_plans], default=0)
        self.nudger_plans.append(n)
        self.settings["nudgers"] = [{k: v for k, v in q.items() if k != "id"} for q in self.nudger_plans]

    def _send_nudger(self, kw: dict):
        """A nudger now: at the strongest storm, or at the storm nearest kw["target"] {x, y} (m)."""
        tgt = kw.get("target") or "strongest"
        if isinstance(tgt, dict):
            tgt = (float(tgt["x"]), float(tgt["y"]))
        try:
            return self.engine.send_nudger(
                tgt, self._motion(kw.get("motion", "mean")), 60.0 * float(kw.get("lead_min", 20.0)),
                aim=1000.0 * float(kw.get("aim_km", 0.0)), strength=float(kw.get("strength", 8.0)),
                radius=1000.0 * float(kw.get("radius_km", 6.0)))
        except ValueError as exc:
            self.engine.note("nudger", f"nudger not sent: {exc}")
            return None

    def _nudgers_step(self) -> None:
        t = self.engine.t
        for n in self.nudger_plans:
            if n["id"] not in self._plans_done and t >= 60.0 * float(n.get("at_min", 0.0)):
                self._plans_done.add(n["id"])
                self._send_nudger(n)

    def _towns(self) -> np.ndarray:
        """(n, 3) float32: world x, y (m) and population of the towns within 1500 km."""
        cs = geo.cities()
        if not cs:
            return np.zeros((0, 3), np.float32)
        x, y = self.proj.fwd(np.array([c["lat"] for c in cs]), np.array([c["lon"] for c in cs]))
        pop = np.array([c["pop"] for c in cs])
        keep = (np.hypot(x, y) < 1.5e6) & (pop >= 100)
        return np.stack([x[keep], y[keep], pop[keep]], axis=1).astype(np.float32)

    def _add_radar(self, kw):
        icao = str(kw.get("icao", "KXXX")).upper()
        if not rd.SITE_NAME.fullmatch(icao):     # a folder of the run is named after it
            raise ValueError(f"not a radar name: {icao[:20]!r} (letters and digits, up to 8)")
        if kw.get("kind") == "dow":
            return self._deploy_dow(kw)
        site = next((x for x in geo.radar_sites() if x["icao"] == icao), None)
        if site is None and ("lat" not in kw or "lon" not in kw):
            raise ValueError(f"{icao} is not a radar site in data/radars.csv (Jackson's radar is KDGX, for example)")
        lat = float(kw.get("lat", site["lat"] if site else self.proj.lat0))
        lon = float(kw.get("lon", site["lon"] if site else self.proj.lon0))
        # the old "alias" key (folded velocities, on by default) is ignored: dealiased is the
        # default now, and 2.5-minute volumes
        # a TDWR (site type 3): C band, its own scans; dealiased too, unless asked for as it really comes
        tdwr = (site is not None and site.get("type") == 3) or kw.get("kind") == "tdwr"
        # an international site (data/radars.csv type 4 = S band, run as a WSR-88D; 5 = C band)
        cband = not tdwr and ((site is not None and site.get("type") == 5) or kw.get("kind") == "cband")
        # a 1990s WSR-88D (radar.LEGACY_VCPS): a WSR-88D site only
        legacy = kw.get("kind") == "legacy" and not tdwr and not cband
        r = rd.Radar(icao=icao, lat=lat, lon=lon,
                     elev_m=float(self.sounding.zsfc) + 20.0,
                     kind="tdwr" if tdwr else "cband" if cband else "legacy" if legacy else "wsr88d",
                     vcp=int(kw.get("vcp", 11 if legacy else 212)), sails=int(kw.get("sails", 1)),
                     alias=not bool(kw.get("dealias", True)), volume_s=60.0 * float(kw.get("volume_min", 2.5)),
                     floor_dbz=float(kw.get("floor", -5.0)), noise=bool(kw.get("noise", True)),
                     clear_air=max(0.0, min(3.0, float(kw.get("clear_air", 1.0)))),
                     export=bool(kw.get("export", True)))
        x, y = self.proj.fwd(lat, lon)
        r.x, r.y = float(x), float(y)
        r.vol_start = self.engine.t if self.engine else 0.0
        self.radars = [q for q in self.radars if q.icao != icao] + [r]
        # radars added during the run are part of its settings too (settings.json, the next run)
        spec = dict({k: kw[k] for k in self.RADAR_KEYS if k in kw}, icao=icao)
        self.settings["radars"] = [q for q in self.settings.get("radars", [])
                                   if q.get("icao", "").upper() != icao] + [spec]
        if self.display_radar is None:
            self.display_radar = icao

    RADAR_KEYS = ("icao", "lat", "lon", "vcp", "sails", "dealias", "volume_min", "floor", "noise", "export",
                  "kind", "gate")

    def _deploy_dow(self, kw):
        """A Doppler on Wheels parked at (lat, lon) -- anywhere, during a run or in its setup -- scanning from now
        (radar.DOW_*): one of DOW_IDS, so GR2Analyst's polling list has it; deployed again elsewhere it is the
        same truck moved.  Its GR2Analyst feed lists only the volumes of this deployment (dow_since): earlier
        ones were made from another place, which GR2Analyst would draw at the new one."""
        icao = str(kw.get("icao", "DOW7")).upper()
        if icao not in rd.DOW_IDS:
            raise ValueError(f"{icao} is not a DOW (one of {', '.join(rd.DOW_IDS)})")
        lat, lon = float(kw["lat"]), float(kw["lon"])
        x, y = self.proj.fwd(lat, lon)
        ground = 0.0
        if self.env is not None and getattr(self.env, "terrain", None) is not None:
            try:
                ground = float(np.ravel(self.env.terrain.height(np.array([[float(x)]]), np.array([[float(y)]])))[0])
            except Exception:
                ground = 0.0
        r = rd.Radar(icao=icao, lat=lat, lon=lon, elev_m=float(self.sounding.zsfc) + ground + 4.0, kind="dow",
                     gate_m=float(kw.get("gate", 75.0)), alias=not bool(kw.get("dealias", True)),
                     floor_dbz=float(kw.get("floor", -5.0)), noise=bool(kw.get("noise", True)),
                     clear_air=max(0.0, min(3.0, float(kw.get("clear_air", 1.0)))), export=bool(kw.get("export", True)))
        r.x, r.y = float(x), float(y)
        r.vol_start = self.engine.t if self.engine else 0.0
        self.radars = [q for q in self.radars if q.icao != icao] + [r]
        self.dow_since[icao] = time.time()
        spec = dict({k: kw[k] for k in self.RADAR_KEYS if k in kw}, icao=icao, kind="dow")
        self.settings["radars"] = [q for q in self.settings.get("radars", [])
                                   if q.get("icao", "").upper() != icao] + [spec]
        if self.engine is not None:
            self.engine.note("radar", f"{icao} deployed at {lat:.4f}, {lon:.4f} ({r.cuts[0].gate:.0f} m gates, "
                                      f"{r.volume_seconds:.0f} s volumes)")
        self.display_radar = icao

    def _add_zone(self, kw):
        z = Zone(**{k: kw[k] for k in ("x0", "y0", "x1", "y1") },
                 rate=float(kw.get("rate", 3.0)), t_start=float(kw.get("t_start", 0.0)),
                 t_end=float(kw.get("t_end", 3 * 3600.0)), strength=float(kw.get("strength", 10.0)),
                 spacing=float(kw.get("spacing", 30000.0)), seed=int(kw.get("seed", 1)))
        z.id = 1 + max([q.id for q in self.zones], default=0)
        self.zones.append(z)

    def _work_ahead(self) -> bool:
        """Anything still to come: a storm start not yet over, an initiation area or
        a boundary still starting storms."""
        t = self.engine.t
        if self.synoptic is not None:
            return True                         # the weather goes on, and makes its own storms
        if any(s.t1 + 60.0 >= t or (s.hand and s.waiting) for s in self.engine.starts):
            return True
        if any(z.t_end > t for z in self.zones):
            return True
        if any(c.get("active") for c in self.cyclones):
            return True
        ao = self._auto()
        if ao.get("on") and float(ao.get("end_min", 0.0)) * 60.0 > t:
            return True
        return any(b.init_rate > 0 and b.init_end > t for b in self.boundaries)

    # ------------------------------------------------------------ boundaries
    def _new_boundary(self, d: dict) -> Boundary:
        """A boundary from the UI / settings.  ``at`` (s) is the model time its
        points were drawn at; they are stored as where the boundary was at t = 0."""
        b = boundary_from_json(d)
        b.vel = None                    # where it meets other boundaries is worked out again (join_at_lows)
        b.id = 1 + max([q.id for q in self.boundaries], default=0)
        if "seed" not in d:
            b.seed = b.id
        b.hour0 = self._solar_hour0(b.points)
        if self.env is not None:
            dl.attach([b], self.env)            # a dynamic dryline's day from the sounding (before its motion is used)
        at = float(d.get("at", 0.0) or 0.0)
        if at:
            b.points = b.anchor(b.points, at)
        return b

    def _solar_hour0(self, pts) -> float | None:
        """Local solar hour at model time 0 where points ``pts`` (m) are: the run's start (UTC) + their longitude / 15."""
        try:
            P = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
            lon = float(np.ravel(self.proj.inv(np.array([P[:, 0].mean()]), np.array([P[:, 1].mean()]))[1])[0])
            return ((self.start_ms / 3.6e6) % 24.0 + lon / 15.0) % 24.0
        except Exception:                       # no clock or projection yet: no day
            return None

    def _update_boundary(self, kw: dict) -> None:
        bid = int(kw.get("id", -1))
        for i, old in enumerate(self.boundaries):
            if old.id != bid:
                continue
            t = self.engine.t if self.engine else 0.0
            d = old.to_json()
            d.update({k: v for k, v in kw.items() if k not in ("id", "points", "at")})
            if "points" in kw:
                d["points"], d["at"] = kw["points"], float(kw.get("at", t))
            else:                       # keep it where it is now, whatever its new motion
                d["points"], d["at"] = old.points_at(t).tolist(), t
            d["vel"] = None             # its own motion; _apply_boundaries joins it at its lows again
            nb = boundary_from_json(d)
            nb.hour0 = self._solar_hour0(nb.points)
            nb.seed = old.seed
            nb._bl = old._bl                    # (its rounds carry over: dryline.attach)
            if self.env is not None:
                dl.attach([nb], self.env)
            nb.points = nb.anchor(nb.points, d["at"])
            nb.id, nb.seed = old.id, old.seed
            if "side" not in kw:
                nb.side = old.side if old.kind == nb.kind else nb.side
            self.boundaries[i] = nb
            break
        self._apply_boundaries()

    def _low_motion(self):
        return low_motion(self.settings.get("low"))

    def _new_texture(self):
        amp = float(self._auto().get("texture", 1.0) or 0.0)
        if amp <= 0 or self.env is None:
            return None
        low = np.asarray(self.env.z_h) <= 1000.0           # it drifts with the 0-1 km wind
        flow = (float(np.mean(self.env.u_ground[low])), float(np.mean(self.env.v_ground[low])))
        return WarmSectorTexture(int(self.settings["seed"]) * 7919 + 17, min(amp, 3.0), flow)

    def _airmasses(self):
        brushes = self.settings.get("wind_brushes") or []
        if not (self.boundaries or self.texture is not None or brushes or self.pockets):
            return None
        return AirMasses(self.boundaries, self.env, self.texture, brushes, self.pockets)

    @staticmethod
    def _domain_shape(dom: dict):
        """A fixed domain's outline in its box ((fx, fy) fractions), or None for the whole box: an ellipse filling
        it, or an outline drawn on the map (the box then its extent)."""
        kind = dom.get("shape") or "rect"
        if kind == "ellipse":
            a = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
            return tuple((0.5 + 0.5 * math.cos(t), 0.5 + 0.5 * math.sin(t)) for t in a)
        if kind == "custom":
            P = [(min(max(float(p[0]), 0.0), 1.0), min(max(float(p[1]), 0.0), 1.0)) for p in dom.get("polygon") or []]
            return tuple(P) if len(P) >= 3 else None
        return None

    def set_pockets(self) -> None:
        """The running run's sounding pockets changed (server /api/run/pockets): built again and put in."""
        if self.env is None:
            return
        self.pockets = None
        self._build_pockets(self.settings, self._hurricane())
        if self.synoptic is None:
            self._apply_boundaries()

    def _build_pockets(self, s: dict, hc: dict) -> None:
        """The run's sounding pockets (pockets.py): each sounding eased into the run's over its radius, its winds
        turned onto the grid as the run's are."""
        specs = s.get("sounding_pockets") or []
        if not specs:
            return
        if hc.get("on") or self._syn_cfg().get("on"):
            self.notes.append("sounding pockets are not used in hurricane or synoptic runs (their air is their own)")
            return
        import dataclasses
        from . import pockets as pk

        def turn(snd_):
            a = float(self.proj.north_angle(self._turn_lon)) if self._turn_lon is not None else 0.0
            if abs(a) <= 0.05:
                return snd_
            gu, gv = self.proj.to_grid(np.asarray(snd_.u), np.asarray(snd_.v), self._turn_lon)
            return dataclasses.replace(snd_, u=np.asarray(gu), v=np.asarray(gv))

        try:
            self.pockets = pk.from_settings(specs, self.env, load_sounding, turn)
        except Exception as exc:
            self.pockets = None
            self.notes.append(f"sounding pockets left out: {exc}")
            return
        if self.pockets:
            from .sounding import diagnostics
            for d, it in zip([d for d in specs if d.get("sounding")], self.pockets.items):
                try:
                    dg = diagnostics(load_sounding(d["sounding"]), south=self.south)
                    extra = (f": MLCAPE {dg.get('mlcape') or 0:.0f} J/kg, 0-6 km shear "
                             f"{dg.get('shear6') or 0:.0f} m/s, 0-1 km SRH {dg.get('srh1') or 0:.0f} m2/s2")
                except Exception:
                    extra = ""
                self.notes.append(f"sounding pocket {it['title'] or 'sounding'} at ({it['x'] / 1000:.0f}, "
                                  f"{it['y'] / 1000:.0f}) km, radius {it['r'] / 1000:.0f} km{extra}")
                if it["dth_max"] > pk.WARN_DTH:
                    self.notes.append(f"sounding pocket {it['title'] or 'sounding'}: its air is up to "
                                      f"{it['dth_max']:.1f} K warmer or colder than the run's below 8 km; across its "
                                      f"{it['r'] * (1 - pk.INNER) / 1000:.0f} km blend that acts as a front and makes "
                                      "its own circulation (and storms on its edge). A wider radius or a closer sounding "
                                      "gives a gentler pocket")

    def _apply_boundaries(self) -> None:
        t = self.engine.t if self.engine else 0.0
        if self.synoptic is not None:           # kept for the next run; this one's air is the simulated weather
            self.settings["boundaries"] = [b.to_json() for b in self.boundaries]
            return
        dl.attach(self.boundaries, self.env)
        self.lows = join_at_lows(self.boundaries, t, self._low_motion()) if self.boundaries else []
        am = self._airmasses()
        if self.engine is not None:
            self.engine.set_airmass(am)
        else:
            self.env.airmass = am
        self.settings["boundaries"] = [b.to_json() for b in self.boundaries]

    @staticmethod
    def _point_on(P: np.ndarray, s: float):
        """Point at arc length s along polyline P, and the unit normal to its left."""
        n = len(P)
        for i in range(n - 1):
            a, b = P[i], P[i + 1]
            L = float(np.hypot(*(b - a)))
            if s <= L or i == n - 2:
                t = min(max(s / max(L, 1.0), 0.0), 1.0)
                d = (b - a) / max(L, 1e-9)
                return a + t * (b - a), np.array([-d[1], d[0]])
            s -= L
        return P[-1], np.array([0.0, 1.0])

    def _boundaries_step(self):
        """Storms fire just ahead of boundaries (on the side away from the air
        mass), mostly at the boundary's hot spots."""
        if self.synoptic is not None:
            return                              # the simulated weather's own fronts fire storms (_synoptic_initiate)
        eng = self.engine
        am = self.env.airmass or None
        area = self._start_box()
        if self._dl_queue:
            self._dryline_towers_step()
        for b in self.boundaries:
            if b.init_rate <= 0 or not (b.init_start <= eng.t <= b.init_end):
                continue
            # its length now: fronts joined at a surface low pivot about it and stretch or shrink
            P = b.points_at(eng.t)
            L = float(np.sum(np.hypot(*np.diff(P, axis=0).T))) if len(P) > 1 else 0.0
            if getattr(b, "trigger", "rate") == "physics":
                if L >= 1000.0 and eng.t >= self._trig_next.get(b.id, 0.0):
                    self._trig_next[b.id] = eng.t + TRIGGER_EVERY
                    try:
                        self._physics_fire(b, P, L, area, am)
                    except Exception as e:       # never stop the run over it
                        eng.note("boundary", f"physics trigger skipped: {e}")
                continue
            # (moving with the day: only in the afternoon, most at ~17 LST -- Boundary.fire_factor)
            if L < 1000.0 or self._rng.random() >= b.init_rate * b.fire_factor(eng.t) * (L / 100e3) * eng.dt / 3600.0:
                continue
            if self._rng.random() < self._line_chance(b, P, eng.t):
                if eng.t - self._line_last.get(b.id, -1e9) < LINE_EVERY:
                    continue
                if self._fire_line(b, P, L, area, am):
                    self._line_last[b.id] = eng.t
                continue
            for _ in range(40):
                sa = self._rng.uniform(0.0, L)
                sp = float(getattr(b, "spacing", 50e3) or 50e3)
                hs = float(hot_spots(b, np.array([sa]), eng.t, spacing=sp)[0]) if b.variation > 0 else 1.0
                if self._rng.random() > 0.15 + 0.85 * hs:
                    continue
                pt, nl = self._point_on(P, sa)
                off = self._rng.uniform(0.4, 1.2) * b.hw + 3000.0 - float(b.bulge(sa, eng.t))
                x, y = pt - b.side * nl * off
                if area is not None and not (area[0] <= x <= area[2] and area[1] <= y <= area[3]):
                    continue                    # outside the firing area or the fixed-size domain
                # its warm side must be open warm sector, not another boundary's air mass (a cold
                # front behind a dryline has the dry slot there: storms started in it die)
                if am is not None and float(am.weight(np.array([x]), np.array([y]), eng.t)[0]) > 0.25:
                    continue
                if self._storm_near(x, y, max(25000.0, 0.6 * sp), echo=bool(self._auto().get("on"))):
                    continue
                why = f"{b.to_json()['label'].lower()} #{b.id}"
                if self._start_storm(x, y, why, axis=math.atan2(-nl[0], nl[1])) is not None:
                    eng.note("boundary", f"storm fired along {why}")
                break

    def _trigger_parcel(self):
        """The run's mixed-layer parcel for the physics trigger: the lowest 100 hPa's mean theta and qv."""
        if self._trig_ml is None:
            s = self.env.sounding
            p, T, q = np.asarray(s.p, float), np.asarray(s.T, float), np.asarray(s.qv, float)
            ml = p >= p[0] - 10000.0
            th = T * (snd.P0 / p) ** snd.KAPPA
            self._trig_ml = (float(th[ml].mean()), float(q[ml].mean()))
        return self._trig_ml

    def _trigger_test(self, b, P, L, am):
        """The physics trigger along boundary b (TRIGGER_*): for points every TRIGGER_STEP along its warm side,
        (x, y, cin, cape, kick K, lift m/s, normal) for each: how its lift takes the local parcel there."""
        eng, s = self.engine, self.env.sounding
        t = eng.t
        n = max(2, int(L / TRIGGER_STEP) + 1)
        sa = np.linspace(0.5 * TRIGGER_STEP, max(L - 0.5 * TRIGGER_STEP, 0.5 * TRIGGER_STEP), n)
        pts, nls = zip(*(self._point_on(P, float(a)) for a in sa))
        pts, nls = np.asarray(pts), np.asarray(nls)
        bul = np.array([float(b.bulge(float(a), t)) for a in sa])
        warm = -b.side * nls                                        # unit normals toward its warm side
        far = b.hw + 3000.0
        Xd, Xm = pts - warm * far, pts + warm * far                 # across its zone: dry (air-mass) and warm side
        if am is None:
            return []
        def at(Q, keys=("dT", "dq", "du", "dv")):
            m = am.maps(Q[:, 0], Q[:, 1], t)
            return {k: (m[k].get() if hasattr(m[k], "get") else np.asarray(m[k])).astype(float) for k in keys}
        at2 = lambda Q: at(Q, ("dT", "dq", "Hm", "dqm"))
        md, mm = at(Xd), at(Xm)
        dn = (md["du"] - mm["du"]) * warm[:, 0] + (md["dv"] - mm["dv"]) * warm[:, 1]   # + : the dry air runs at the moist
        conv = np.maximum(dn, 0.0) / TRIGGER_SCALE                 # its broad (mesoscale) convergence
        if getattr(b, "_bl", None) is not None:
            zi = b._bl.zi(t)                   # a dynamic dryline: the moist side's own mixed layer
        elif b.has_day():
            lo, hi, c, w = DIURNAL_BL
            from .boundaries import diurnal_pulse
            zi = lo + (hi - lo) * float(diurnal_pulse(b.hour(t), c, w))
        else:
            zi = TRIGGER_ZI
        wl0 = conv * zi
        th0, q0 = self._trigger_parcel()
        zz, p, T, qv = (np.asarray(a, float) for a in (s.z, s.p, s.T, s.qv))
        out = []
        for a in TRIGGER_AHEAD:
            X = pts + warm * (b.hw + a - bul)[:, None]              # where it would fire
            mx = at2(X)
            wl = wl0 * math.exp(-(a - TRIGGER_AHEAD[0]) / TRIGGER_FADE)
            kick = TRIGGER_K * np.cbrt(np.maximum(wl - TRIGGER_W0, 0.0))
            # the parcel there: its air mass's warmth and drying, and a moist wedge shallower than the mixed layer
            hm = mx["Hm"] + wl * TRIGGER_TAU                       # (deepened by its own lift)
            wet = 1.0 - mx["dqm"] * np.clip((TRIGGER_ML - hm) / TRIGGER_ML, 0.0, 1.0)
            for i in range(n):
                if wl[i] <= TRIGGER_W0:
                    continue
                th = th0 + float(mx["dT"][i]) + float(kick[i])
                q = q0 * (1.0 - float(mx["dq"][i])) * float(wet[i])
                r = snd.lift_parcel(zz, p, T, qv, 0, p0=p[0], t0=th * (p[0] / snd.P0) ** snd.KAPPA, q0=q)
                out.append((float(X[i, 0]), float(X[i, 1]), float(r["cin"]), float(r["cape"]), float(kick[i]),
                            float(wl[i]), nls[i]))
        return out

    def _physics_fire(self, b, P, L, area, am) -> None:
        """Boundary b's physics trigger (TRIGGER_*): fire one storm, by chance, where it is through the cap."""
        eng = self.engine
        if b.has_day() and b.fire_factor(eng.t) <= 0.0 and b.hour(eng.t) < 9.0:
            if getattr(b, "_bl", None) is not None:
                b._bl.ready = []
            return                                                  # (before ~9 LST nothing can: save the work)
        if getattr(b, "_bl", None) is not None:
            return self._dryline_round(b, P, L, area, am)
        sp = float(getattr(b, "spacing", 50e3) or 50e3)
        ok = []
        for x, y, cin, cape, kick, wl, nl in self._trigger_test(b, P, L, am):
            if cin < -TRIGGER_CIN or cape < TRIGGER_CAPE:
                continue
            if area is not None and not (area[0] <= x <= area[2] and area[1] <= y <= area[3]):
                continue
            if am is not None and float(am.weight(np.array([x]), np.array([y]), eng.t)[0]) > 0.25:
                continue
            ok.append((cin, cape, x, y, kick, wl, nl))
        if not ok or self._rng.random() >= TRIGGER_P:
            return
        ok.sort(key=lambda q: (-q[0], -q[1]))                      # least CIN, then most CAPE
        for cin, cape, x, y, kick, wl, nl in ok:
            if any(math.hypot(q.x - x, q.y - y) < sp for q in eng.starts      # (where it fired, not where it is now)
                   if q.t0 > eng.t - TRIGGER_MEMORY and q.why not in ("tower", "latch")):
                continue
            if self._storm_near(x, y, max(25000.0, sp), echo=hasattr(eng, "patches")):
                continue
            why = f"{b.to_json()['label'].lower()} #{b.id}"
            if self._start_storm(x, y, why, axis=math.atan2(-nl[0], nl[1])) is not None:
                eng.note("boundary", f"storm fired along {why}: its lift ({wl:.2f} m/s) kicked the parcel "
                                     f"{kick:.1f} K, through the cap (CIN {cin:.0f} J/kg, CAPE {cape:.0f} J/kg)")
            return

    def _dryline_round(self, b, P, L, area, am) -> None:
        """A dynamic dryline's physics trigger: its readiness along the line for the sky, and its initiating round
        when the cap first breaks (ROUND_*), then single storms as before once ROUND_GAP has passed."""
        eng, bl, r = self.engine, b._bl, self._rng
        tests = self._trigger_test(b, P, L, am)
        ready = []
        for x, y, cin, cape, kick, wl, nl in sorted(tests, key=lambda q: -q[2]):
            if cape < TRIGGER_CAPE:
                continue
            rd_ = min(max((cin + ROUND_CIN_LOOK) / (ROUND_CIN_LOOK - TRIGGER_CIN), 0.0), 1.0)
            if rd_ > 0.3 and all(math.hypot(x - q[0], y - q[1]) > 8000.0 for q in ready):
                ready.append((x, y, rd_))
        bl.ready = ready[:40]
        if eng.t - bl.last_round < ROUND_GAP or b.hour(eng.t) < ROUND_FROM:
            return
        day = math.floor((b.hour0 + eng.t / 3600.0 - dl.SUNRISE) / 24.0)
        if bl.day_rounds.get(day, 0) >= ROUNDS_PER_DAY:
            return
        def usable(x, y):
            if area is not None and not (area[0] <= x <= area[2] and area[1] <= y <= area[3]):
                return False
            return am is None or float(am.weight(np.array([x]), np.array([y]), eng.t)[0]) <= 0.25
        cand = [q for q in tests if q[2] >= -ROUND_CIN and q[3] >= TRIGGER_CAPE and usable(q[0], q[1])]
        if not any(q[2] >= -TRIGGER_CIN for q in cand):
            return                                                  # the cap holds everywhere yet
        sp = max(ROUND_SPACING, 0.35 * float(getattr(b, "spacing", 50e3) or 50e3))
        margin = lambda q: min(max((q[2] + ROUND_CIN) / ROUND_CIN, 0.0), 1.0) * min(max(q[3] / 2000.0, 0.4), 1.0)
        picks = []
        for q in sorted(cand, key=lambda q: -margin(q)):
            x, y = q[0], q[1]
            if any(math.hypot(x - p[0], y - p[1]) < sp for p in picks):
                continue
            if any(math.hypot(s.x - x, s.y - y) < sp for s in eng.starts
                   if s.t0 > eng.t - TRIGGER_MEMORY and s.why not in ("tower", "latch", "thermal")):
                continue
            if self._storm_near(x, y, 0.8 * sp, echo=hasattr(eng, "patches")):
                continue
            picks.append(q)
            if len(picks) >= ROUND_MAX:
                break
        if not picks:
            return
        vx, vy = b.velocity_at(eng.t)
        why = f"{b.to_json()['label'].lower()} #{b.id}"
        for q in picks:
            x, y, cin, cape, kick, wl, nl = q
            m = min(max(margin(q) * r.uniform(*ROUND_JITTER), 0.0), 1.0)
            delay = r.uniform(0.0, ROUND_SPREAD) * (1.1 - 0.6 * m)
            fx, fy = x + vx * delay, y + vy * delay                 # (it rides the line meanwhile)
            self._dl_queue.append({"t": eng.t + delay, "x": fx, "y": fy, "m": m, "b": b.id, "why": why,
                                   "strength": ROUND_PUSH[0] + (ROUND_PUSH[1] - ROUND_PUSH[0]) * m,
                                   "axis": math.atan2(-nl[0], nl[1]), "cin": cin, "cape": cape})
            bl.towers.append((fx, fy, eng.t + delay, m))
        self._dl_queue.sort(key=lambda q: q["t"])
        bl.towers = [w for w in bl.towers if w[2] > eng.t - 3 * 3600.0]
        bl.last_round, bl.rounds = eng.t, bl.rounds + 1
        bl.day_rounds[day] = bl.day_rounds.get(day, 0) + 1
        best = max(picks, key=lambda q: q[2])
        eng.note("boundary", f"initiating round {bl.rounds} on {why}: {len(picks)} towers going up over the next "
                             f"{ROUND_SPREAD / 60:.0f} min (best CIN {best[2]:.0f} J/kg, CAPE {best[3]:.0f} J/kg); "
                             "the weaker ones may not make it")

    def _dryline_towers_step(self) -> None:
        """Start the towers of a dynamic dryline's round that are due (_dryline_round)."""
        eng = self.engine
        while self._dl_queue and self._dl_queue[0]["t"] <= eng.t:
            q = self._dl_queue.pop(0)
            if self._storm_near(q["x"], q["y"], 15000.0, echo=False):
                continue
            if self._start_storm(q["x"], q["y"], q["why"], strength=q["strength"], axis=q["axis"]) is not None:
                eng.note("boundary", f"tower on {q['why']}: push {q['strength']:.1f} m/s "
                                     f"(CIN {q['cin']:.0f} J/kg, CAPE {q['cape']:.0f} J/kg)")

    def _auto_zoom_step(self) -> None:
        """The auto tornado zoom (AZ_*): on each new look of the warnings at the storms, the Vrot history; then each
        of its own zooms kept or taken off, and new ones (up to its max) put on the storms whose tornadogenesis looks
        most imminent -- beside the zooms running (they share their nest levels), never on a storm a zoom is on."""
        from . import tornado as tz
        wc, eng = self.warnings, self.engine
        t = getattr(wc, "last_t", None)
        if t is None or t == self._az_seen:
            return
        self._az_seen = t
        storms = wc.last_storms
        for s in storms:
            self._az_hist.setdefault(s["storm"], collections.deque(maxlen=12)).append((t, float(s["vrot"])))
        live = {s["storm"] for s in storms}
        for k in [k for k in self._az_hist if k not in live and t - self._az_hist[k][-1][0] > 900.0]:
            del self._az_hist[k]
        az = self.settings.get("auto_zoom") or {}
        zooms = {z.id: z for z in eng.zooms}
        self._az_zooms = {k: v for k, v in self._az_zooms.items() if k in zooms}   # (removed some other way)
        if not az.get("on"):
            self._az_status = ""
            return
        # its own zooms: kept while their rotation lives, taken off once it has been gone its release time -- never
        # while there is a tornado in one (_zoom_tornado): the radar finds one near it, or its own grid's winds are EF0
        release = 60.0 * min(float(az.get("release_min", 8.0) or 8.0), 8.0)
        for zid, rec in list(self._az_zooms.items()):
            z = zooms[zid]
            last = z.track[-1] if z.track else None
            alive = bool(last and t - last[0] <= 120.0 and last[4] >= tz.FOLLOW_ZETA)
            tor, tor_xy = self._zoom_tornado(z, t)
            if tor:
                alive = True
                rec["genesis"] = True
                rec["seen"] = t
            near_s = [s for s in storms if min(math.hypot(s["x"] - z.x, s["y"] - z.y),
                                               math.hypot(s.get("tx", s["x"]) - z.x, s.get("ty", s["y"]) - z.y)) < 18000.0]
            # did a tornado form: the radar's Vrot at tornado strength, one confirmed, or EF0 on the zoom's own grid
            st = next((s for s in storms if s["storm"] == rec["storm"]), None)
            if st is None and near_s:
                st = min(near_s, key=lambda s: math.hypot(s["x"] - z.x, s["y"] - z.y))
                rec["storm"] = st["storm"]
            if st is None and any(math.hypot(tr.last[1] - z.x, tr.last[2] - z.y) < 18000.0 and t - tr.last[0] <= 180.0
                                  for tr in eng.tracks.live):
                rec["seen"] = t                   # (a storm track there the warnings do not list yet: a new id)
            held = bool(getattr(z, "twin", None)) or rec.get("companion") is not None
            if held:
                # (a twin box or a companion: _az_twins keeps it on its vortices -- not moved onto the storm's rotation)
                rec.pop("weak", None)
                if st is not None:
                    rec["seen"] = t
                    alive = alive or st["tornado"] or st["vrot"] >= AZ_KEEP_VROT
            elif tor and tor_xy is not None:
                # a tornado in it: kept on the tornado itself (never moved onto a storm's rotation, which could be a
                # neighbour's after the storms were matched again)
                own = z.found is not None and z.found[2] >= tz.FOLLOW_ZETA and getattr(z, "lost_since", None) is None
                if not own and math.hypot(tor_xy[0] - z.x, tor_xy[1] - z.y) > AZ_ONTO:
                    z.recentre(*tor_xy)
                    self._frame_now = True
            elif st is not None:
                rec["seen"] = t
                # its storm's rotation: the tornado, else the strongest low-level rotation by the updraft
                gx, gy = (st["tx"], st["ty"]) if st["tornado"] else (st.get("rx", st["x"]), st.get("ry", st["y"]))
                off = math.hypot(gx - z.x, gy - z.y)
                own = z.found is not None and z.found[2] >= tz.FOLLOW_ZETA and getattr(z, "lost_since", None) is None
                weak = self._az_weak(rec, z, st, gx, gy, t) if own and off > AZ_ONTO else False
                if not weak and (not own or off <= AZ_ONTO):
                    rec.pop("weak", None)
                if off > AZ_ONTO and (not own or weak):
                    z.recentre(gx, gy)
                    rec.pop("weak", None)
                    self._frame_now = True
                    if t - rec.get("onto_note", -1e9) > 600.0:
                        rec["onto_note"] = t
                        eng.note("nest", f"auto tornado zoom #{zid} back onto storm #{st['storm']}'s rotation "
                                         f"({off / 1000:.1f} km off it, "
                                         + (f"on a very weak spin for {AZ_WEAK_FOR / 60:.0f} min)" if weak else
                                            "no vortex of its own)"))
                    off = 0.0
                alive = alive or ((st["tornado"] or st["vrot"] >= AZ_KEEP_VROT) and off <= AZ_KEEP_NEAR)
            if alive or t - rec["born"] < AZ_SETTLE:
                rec["alive"] = t
            if rec.get("build"):
                self._az_build(zid, rec, z, self._az_own_storm(rec, z, st), tor, t)
            if tor:
                continue                          # (a tornado in it: none of the rules below take it off)
            if st is None and t - rec.get("seen", rec["born"]) >= AZ_GONE and t - rec["born"] >= AZ_SETTLE:
                eng.tornado_clear(zid)
                self._az_skip[rec["storm"]] = t + AZ_SKIP
                del self._az_zooms[zid]
                eng.note("nest", f"auto tornado zoom off: storm #{rec['storm']} is gone")
                self._az_next = t + AZ_COOLDOWN
                self._frame_now = True
                continue
            if (st is not None and (st["tornado"] or st["vrot"] >= rd.TVS_VROT)) or self._own_tornado(z, t) is not None:
                rec["genesis"] = True
            if not rec.get("genesis") and t - rec["born"] >= AZ_FAIL:
                eng.tornado_clear(zid)
                self._az_skip[rec["storm"]] = t + AZ_SKIP
                del self._az_zooms[zid]
                eng.note("nest", f"auto tornado zoom off storm #{rec['storm']}: no tornado formed in "
                                 f"{AZ_FAIL / 60:.0f} min")
                self._az_next = t + AZ_COOLDOWN
                self._frame_now = True
                continue
            if t - rec["alive"] >= release:
                eng.tornado_clear(zid)
                self._az_skip[rec["storm"]] = t + AZ_SKIP
                del self._az_zooms[zid]
                eng.note("nest", f"auto tornado zoom off storm #{rec['storm']}: no rotation there for {release / 60:.0f} min")
                self._az_next = t + AZ_COOLDOWN
                self._frame_now = True
        try:
            self._az_twins(storms, t, az)
        except Exception as exc:                  # never stop the run over it
            eng.note("nest", f"auto tornado zoom twins skipped: {exc}")
        # (a storm's companion zooms count as its one storm against "storms at once")
        mine = len({r["storm"] for r in self._az_zooms.values()})
        want = max(1, min(int(az.get("max", 1) or 1), MAX_AUTO_ZOOMS))
        on = ", ".join(sorted({f"#{r['storm']}" for r in self._az_zooms.values()}))
        # a tornado on the ground that no zoom is on goes first, past the speed target's hold, the cooldown and the
        # zoom limit (a zoom of its own with no tornado in it makes way): it was waited for behind all three, and
        # one under a storm the warnings do not list yet (followed under 10 min, or its track renamed in a merge)
        # was never seen at all
        user_max = max(1, min(int(getattr(self, "_az_user_max", want) or want), MAX_AUTO_ZOOMS))
        if self._az_tornado_first(az, storms, t, mine, max(want, user_max)):
            return
        if az.get("hold"):                    # the speed target leaves no time for a zoom (speedgov.py)
            self._az_status = (f"on storm{'s' if mine > 1 else ''} {on}; " if mine else "") + "held: no time for another zoom"
            return
        if mine >= want or t < self._az_next:
            self._az_status = (f"on storm{'s' if mine > 1 else ''} {on}" if mine else "watching the storms") + (
                " (just released a zoom)" if t < self._az_next else "")
            return
        from .engine import MAX_ZOOMS
        if len(eng.zooms) >= MAX_ZOOMS:
            self._az_status = f"waiting: {MAX_ZOOMS} zooms are running"
            return
        lead = AZ_LEAD.get(str(az.get("sensitivity") or "normal"), AZ_LEAD["normal"])
        tvs = rd.TVS_VROT
        taken = {r["storm"] for r in self._az_zooms.values()}
        best = None
        for s in storms:
            sid, vrot = s["storm"], float(s["vrot"])
            if sid in taken or (self._az_skip.get(sid, -1.0) > t and not s["tornado"]) or any(
                    d[3] == sid and d[2] > t for d in self._az_declined):
                continue
            if self._az_covered(s):
                continue                          # a zoom (yours or its own) is on it already
            k = self.storm_scale(s["x"], s["y"])
            mature = s["age"] >= AZ_AGE and s["w"] >= AZ_W * k
            if not (mature or s["tornado"] or vrot >= tvs):    # (at tornado strength: however young the storm)
                continue
            why = None
            if s["tornado"]:
                why, score = "a tornado is on the ground", 100.0 + vrot
            elif vrot >= tvs:
                why, score = f"low-level Vrot {vrot:.0f} m/s: at tornado strength now", 80.0 + vrot
            elif vrot >= AZ_MIN_FRAC * tvs:
                eta, rate = az_genesis_eta(self._az_hist.get(sid, ()), t, vrot, tvs)
                if eta is not None and eta <= lead * (AZ_BUILD_EARLY if self._az_builds(az) else 1.0):
                    why = (f"low-level Vrot {vrot:.1f} m/s rising {rate * 60.0:.1f} m/s a minute: tornado strength "
                           f"({tvs:.0f} m/s) in ~{max(eta / 60.0, 0.5):.0f} min")
                    score = 50.0 - eta / 60.0
            if why is not None and (best is None or score > best[0]):
                best = (score, s, why)
        if best is None:
            n = len(storms)
            self._az_status = (f"on storm{'s' if mine > 1 else ''} {on}; " if mine else "") + \
                f"watching {n} storm{'s' if n != 1 else ''}"
            return
        _, s, why = best
        x0, y0 = (s["tx"], s["ty"]) if s["tornado"] else (s["x"], s["y"])
        here = [n.patch for lvl in reversed(tz._levels(eng)) for n in lvl.items] + list(eng.patches)
        try:
            got = tz.low_vortex(here, x0, y0, AZ_REACH)
        except Exception:                     # (the zoom aligns itself anyway, within tornado.SNAP_KM)
            got = None
        px, py = (got[0], got[1]) if got is not None else (x0, y0)
        spot = self._az_spot(float(px), float(py), bool(s["tornado"]))
        if spot is None:                      # (its rotation is one a zoom is on: another storm first)
            self._az_skip[s["storm"]] = t + AZ_COOLDOWN
            self._az_status = f"on storm{'s' if mine > 1 else ''} {on}" if mine else "watching the storms"
            return
        detail = str(az.get("detail") or "ultra")
        if detail not in tz.DETAIL or detail in ("pc10", "pc1"):
            detail = "ultra"                 # (the PC explosion grids only by hand)
        detail = self._az_affordable(detail)
        size = float(az.get("size_km") or tz.DETAIL[detail][2])
        # building up (no tornado yet): on at its first, cheaper detail, refined as the tornado comes (_az_build)
        # (not when its rotation is already where the build-up would finish: it went on at Medium at 134% of tornado
        # strength and was rebuilt at the next look -- two builds back to back, a 20 s hitch)
        start = (self._az_builds(az, detail)
                 if not s["tornado"] and float(s["vrot"]) < AZ_BUILD_FINAL * float(rd.TVS_VROT) else None)
        put = start or detail
        if start:
            size *= tz.DETAIL[start][2] / tz.DETAIL[detail][2]
        try:
            z = eng.tornado_box(spot[0], spot[1], size, put, snap_km=spot[2], core=bool(az.get("core")) and not eng.zooms and not start,
                                core_dx=az.get("core_dx"), core_km=az.get("core_km"), add=bool(eng.zooms))
        except ValueError as exc:
            eng.note("nest", f"auto tornado zoom could not go on storm #{s['storm']}: {exc}")
            self._az_next = t + 2 * AZ_COOLDOWN
            return
        self._az_zooms[z.id] = {"storm": s["storm"], "born": t, "alive": t}
        if self.gov is not None:
            self.gov.outside_change()
        if start:
            self._az_zooms[z.id]["build"] = {"from": start}
            z.build_cap = start
            why += f"; building up from {start} to {detail} as the tornado comes"
        self._frame_now = True
        self._time_left = 6
        on = ", ".join(f"#{r['storm']}" for r in self._az_zooms.values())
        self._az_status = f"on storm{'s' if len(self._az_zooms) > 1 else ''} {on}: {why}"
        eng.note("nest", f"auto tornado zoom #{z.id} on storm #{s['storm']} ({z.detail}): {why}")

    def _az_affordable(self, detail: str, z=None) -> str:
        """``detail``, or the finest coarser one the speed target measures room for now (SpeedGovernor.affordable),
        so a zoom goes on (or builds up) at what it will keep -- it went on at Ultra and was coarsened four rungs in
        the next look, its nests rebuilt at each."""
        from . import speedgov as sg
        if self.gov is None or detail not in sg.LADDER:
            return detail
        try:
            room = self.gov.affordable(exclude=z)
        except Exception:                         # never stop a zoom over it
            return detail
        if room is None or room not in sg.LADDER:
            return detail
        return room if sg.LADDER.index(room) < sg.LADDER.index(detail) else detail

    def _az_builds(self, az: dict, detail: str | None = None):
        """The auto zoom's first detail when it builds up (its "build" setting): "build_from" if that is coarser than
        ``detail`` (the detail asked for) and the run's grid has it, else None (straight on at the detail).  Without
        ``detail``: whether it builds up at all."""
        from . import speedgov as sg
        if not az.get("build", True):
            return None
        start = str(az.get("build_from") or "medium")
        if detail is None:
            return start
        rungs = sg.ladder_for(self.engine.env.grid, detail)
        if start not in sg.LADDER or detail not in sg.LADDER or start not in rungs:
            return None
        return start if sg.LADDER.index(start) < sg.LADDER.index(detail) else None

    def _az_build(self, zid: int, rec: dict, z, st, tor: bool, t: float) -> None:
        """An auto zoom building up (rec["build"]): refined toward the detail asked for now (the auto zoom's, which
        the speed target sets) as its storm nears tornadogenesis -- part way at AZ_BUILD_MID of tornado strength, all
        the way at AZ_BUILD_FINAL (or genesis within AZ_BUILD_ETA s by the radar's trend), at once on a tornado.  Its
        build_cap keeps the speed target from refining it past where it has got to meanwhile."""
        from . import speedgov as sg
        from . import tornado as tz
        eng = self.engine
        az = self.settings.get("auto_zoom") or {}
        want = str(az.get("detail") or "ultra")
        if want not in sg.LADDER:
            want = "ultra"
        want = self._az_affordable(want, z)
        cur = z.detail
        if getattr(z, "build_cap", None) is None:
            z.build_cap = cur                     # (a regrid's new zoom: held where it has got to again)
        if cur not in sg.LADDER or sg.LADDER.index(cur) >= sg.LADDER.index(want):
            rec.pop("build", None)                # (there already: the speed target took it there, or it was asked
            z.build_cap = None                    # for coarser meanwhile)
            return
        tvs = float(rd.TVS_VROT)
        vr = float(st["vrot"]) / tvs if st is not None else 0.0
        last = z.track[-1] if getattr(z, "track", None) else None
        vw = float(last[5]) / tz.CORE_ON_WIND if last and len(last) > 5 and t - last[0] <= 3.0 * tz.FOLLOW_EVERY else 0.0
        p = max(vr, vw)
        eta = None
        if st is not None and not st.get("tornado"):
            eta, _ = az_genesis_eta(self._az_hist.get(st["storm"], ()), float(getattr(self.warnings, "last_t", t) or t),
                                    float(st["vrot"]), tvs)
        rungs = [d for d in sg.ladder_for(eng.env.grid, want) if sg.LADDER.index(d) > sg.LADDER.index(cur)]
        if not rungs:
            rec.pop("build", None)
            z.build_cap = None
            return
        if tor or (st is not None and st.get("tornado")):
            to, why = want, "a tornado is on the ground"
        elif p >= AZ_BUILD_FINAL or (eta is not None and eta <= AZ_BUILD_ETA):
            to = want
            why = (f"tornadogenesis in ~{max(eta, 0):.0f} s by the rotation's trend" if eta is not None and eta <= AZ_BUILD_ETA
                   else f"low-level rotation {p * 100:.0f}% of tornado strength")
        elif p >= AZ_BUILD_MID and not rec["build"].get("mid") and self._az_build_mid(rungs[:-1], want):
            to, why = self._az_build_mid(rungs[:-1], want), f"low-level rotation {p * 100:.0f}% of tornado strength"
        else:
            return
        try:
            eng.tornado_detail(to, z.id)
        except ValueError as exc:
            if t - rec["build"].get("fail", -1e9) > 120.0:
                rec["build"]["fail"] = t
                eng.note("nest", f"auto tornado zoom #{zid} could not build up to {to}: {exc}")
            return
        if to == want:
            rec.pop("build", None)
            z.build_cap = None
            # its box: the one asked for (each step scaled it, and a level's room inside the one outside it trimmed it:
            # Medium 14 km -> Ultra came out 5.25 km, not 6)
            box = float(az.get("size_km") or tz.DETAIL[want][2])
            if abs(z.size_km - box) > 0.05 * box:
                try:
                    z.box_max = box
                    eng.tornado_resize(box, z.id)
                except (ValueError, AttributeError) as exc:
                    eng.note("nest", f"auto tornado zoom #{zid}: its box not back to {box:g} km: {exc}")
        else:
            rec["build"]["mid"] = True
            z.build_cap = to
        if self.gov is not None:
            self.gov.outside_change()
        self._frame_now = True
        eng.note("nest", f"auto tornado zoom #{zid} built up {cur} -> {to}"
                         f"{'' if to == want else ' (on its way to ' + want + ')'}: {why}")

    def _az_build_mid(self, rungs: list, want: str):
        """The build-up's step part way: of ``rungs`` (coarser than ``want``), the finest whose finest spacing is a
        whole 2-5 x ``want``'s on this run's grid, so ``want``'s levels go on inside it and keep it (High 111 m on
        the way to Ultra 56 m); None if none is (an 83 m level on the way to 56 m was thrown away at the last step)."""
        from . import tornado as tz
        g = self.engine.env.grid
        coarse = g.dx > 1000.0 + 1e-6

        def fin(d):
            r = tz.plan(g.dx, d, coarse)
            return g.dx / math.prod(r) if r else g.dx
        fw = fin(want)
        ok = [d for d in rungs if any(abs(fin(d) / fw - k) < 0.02 * k for k in (2, 3, 4, 5))]
        return ok[-1] if ok else None

    def _az_build_tick(self) -> None:
        """Between the warnings' looks: each auto zoom building up looked at again whenever its own grid has a new
        look at its vortex (every tornado.FOLLOW_EVERY s of model time), so the last step lands seconds before the
        tornado and not up to a minute after."""
        if not any(r.get("build") for r in self._az_zooms.values()):
            return
        eng = self.engine
        storms = getattr(self.warnings, "last_storms", None) or []
        zs = {z.id: z for z in eng.zooms}
        for zid, rec in list(self._az_zooms.items()):
            b = rec.get("build")
            z = zs.get(zid)
            if not b or z is None or not z.track or z.track[-1][0] <= b.get("seen", -1.0):
                continue
            b["seen"] = z.track[-1][0]
            st = next((s for s in storms if s["storm"] == rec["storm"]), None)
            self._az_build(zid, rec, z, self._az_own_storm(rec, z, st), self._zoom_tornado(z, eng.t)[0], eng.t)

    def _az_own_storm(self, rec: dict, z, st):
        """The warnings' storm ``st`` as zoom ``z`` sees it: a companion zoom's is its own rotation peak (the storm's
        second, if that is the nearer), so its build-up follows its own mesocyclone and not the storm's main one."""
        if st is None or rec.get("companion") is None:
            return st
        d1 = math.hypot(float(st.get("rx", st["x"])) - z.x, float(st.get("ry", st["y"])) - z.y)
        d2 = math.hypot(float(st.get("rx2", st["x"])) - z.x, float(st.get("ry2", st["y"])) - z.y)
        if float(st.get("vrot2", 0.0) or 0.0) > 0.0 and d2 < d1:
            return dict(st, vrot=float(st["vrot2"]), rx=st["rx2"], ry=st["ry2"],
                        tornado=bool(self._zoom_tornado(z, float(st.get("t", 0.0) or self.engine.t), True)[0]))
        return st

    def _az_in_box(self, z, x: float, y: float, margin: float = 700.0) -> bool:
        """Is ground point (x, y) inside zoom ``z``'s finest box, ``margin`` m in from its edge?  (A tornado within
        8 km of a zoom's middle counted as zoomed on: a twin 4-7 km from a 6 km box's middle never got one.)"""
        h = 500.0 * float(getattr(z, "size_km", 0.0) or 0.0) - margin
        return h > 0.0 and abs(x - z.x) <= h and abs(y - z.y) <= h

    def _az_vortices(self, st, z, start: bool = True) -> list:
        """The vortices near zoom ``z`` [(x, y, kind, strength)]: the tornadoes the radar finds within AZ_TWIN_REACH
        (strength: their Vrot), then its storm's rotation peaks (``st``: the warnings' storm), each AZ_TWIN_SEP from
        the ones before."""
        out = []
        for c in getattr(self.tornadoes, "items", None) or []:
            if getattr(c, "found", False) and getattr(c, "seen", 0.0) >= AZ_TOR_SEEN \
                    and math.hypot(c.x - z.x, c.y - z.y) <= AZ_TWIN_REACH:
                out.append((float(c.x), float(c.y), "tornado", 100.0 + float(getattr(c, "vrot", 0.0) or 0.0)))
        if st is not None:
            from . import tornado as tz
            tvs = float(rd.TVS_VROT)
            # the storm's main rotation peak is the zoom's own mesocyclone (the radar's coarser grid puts it a few km
            # off the zoom's vortex: it was taken for a second one) -- a second only beside a tornado-strength vortex
            # the zoom's own grid holds, and itself at AZ_TWIN_FRAC of tornado strength
            f = getattr(z, "found", None)
            own_real = (f is not None and float(f[2]) >= tz.CORE_ON_ZETA * 0.5
                        and z.track and self.engine.t - z.track[-1][0] <= 2.0 * tz.FOLLOW_EVERY)
            rot = ([(float(st.get("rx", st["x"])), float(st.get("ry", st["y"])), "meso", float(st["vrot"]))]
                   if not start or (own_real and float(st["vrot"]) >= AZ_TWIN_FRAC * tvs) else [])
            if float(st.get("vrot2", 0.0) or 0.0) >= AZ_TWIN_FRAC * tvs:
                rot.append((float(st["rx2"]), float(st["ry2"]), "meso", float(st["vrot2"])))
            for r in rot:
                if math.hypot(r[0] - z.x, r[1] - z.y) <= AZ_TWIN_REACH and \
                        not any(math.hypot(r[0] - o[0], r[1] - o[1]) < AZ_TWIN_SEP for o in out):
                    out.append(r)
        return out

    def _az_twins(self, storms, t: float, az: dict) -> None:
        """Twin tornadoes and cyclic supercells: each auto zoom's storm with a second vortex outside its box (a
        tornado the radar finds, or its second rotation peak at AZ_TWIN_FRAC of tornado strength) gets it zoomed on
        too -- one box holding both (moved with the storm between them) while they are close, else a companion zoom
        on the second.  Held while both last; when one is gone AZ_TOR_HOLD, the box goes back to its usual size on
        the one left (a cyclic supercell: the new mesocyclone), and a companion whose vortex is gone comes off."""
        from . import tornado as tz
        from .engine import MAX_ZOOMS
        eng = self.engine
        zs = {z.id: z for z in eng.zooms}
        by_storm = {s["storm"]: s for s in storms}
        for zid, rec in list(self._az_zooms.items()):
            z = zs.get(zid)
            if z is None or rec.get("companion") is not None:
                continue
            st = by_storm.get(rec["storm"])
            tw = getattr(z, "twin", None)
            # (holding twins: both followed among all its storm's peaks; starting: the main one only as said above)
            vs = self._az_vortices(st, z, start=tw is None)
            usual = tz.DETAIL[z.detail][2] if z.detail in tz.DETAIL else z.size_km
            if tw is not None:
                self._az_twin_update(z, rec, tw, vs, st, t, usual)
                continue
            own = (float(z.found[3]), float(z.found[4])) if getattr(z, "found", None) is not None else (z.x, z.y)
            cands = [v for v in vs if math.hypot(v[0] - own[0], v[1] - own[1]) >= AZ_TWIN_SEP
                     and not any(self._az_in_box(q, v[0], v[1], AZ_TWIN_MARGIN) for q in eng.zooms)]
            if not cands:
                continue
            s2 = max(cands, key=lambda v: v[3])
            sep = math.hypot(s2[0] - own[0], s2[1] - own[1])
            need = max(usual, (sep + 2.0 * AZ_TWIN_MARGIN) / 1000.0)
            what = "twin tornado" if s2[2] == "tornado" else "second mesocyclone"
            box0 = float(z.box_max)
            if need <= AZ_TWIN_BOX * usual and self._az_twin_place(z, own, s2[:2], st, need):
                z.twin = {"p": own, "s": s2[:2], "pt": t, "st": t, "kind": s2[2], "box0": box0}
                eng.note("nest", f"auto tornado zoom #{zid} holds storm #{rec['storm']}'s {what} too, "
                                 f"{sep / 1000:.1f} km from its vortex: one {need:.3g} km box between them")
                if self.gov is not None:
                    self.gov.outside_change()
                self._frame_now = True
                continue
            if len(eng.zooms) >= MAX_ZOOMS:
                continue
            self._az_companion(zid, rec, s2, st, t, az, what)
        # companions: off when their vortex is gone, or once two zooms of a storm sit on the same vortex
        for zid, rec in list(self._az_zooms.items()):
            if rec.get("companion") is None or zid not in zs:
                continue
            z = zs[zid]
            lead = zs.get(rec["companion"])
            same = lead is not None and self._az_in_box(lead, z.x, z.y, AZ_TWIN_MARGIN)
            if self._zoom_tornado(z, t)[0] and not same:
                rec["vortex_t"] = t
            elif getattr(z, "found", None) is not None and z.found[2] >= tz.FOLLOW_ZETA and not same:
                rec["vortex_t"] = t
            if same or t - rec.get("vortex_t", rec["born"]) > AZ_TOR_HOLD:
                eng.tornado_clear(zid)
                del self._az_zooms[zid]
                eng.note("nest", f"auto tornado zoom #{zid} (a companion on storm #{rec['storm']}) off: "
                                 + ("its vortex is inside the other zoom now" if same else "its vortex is gone"))
                self._frame_now = True

    def _az_twin_place(self, z, p, s, st, need_km: float) -> bool:
        """Zoom ``z``'s box ``need_km`` between vortices ``p`` and ``s``, moving with the storm (its anchor)."""
        eng = self.engine
        mx, my = 0.5 * (p[0] + s[0]), 0.5 * (p[1] + s[1])
        vx, vy = (float(st["vx"]), float(st["vy"])) if st is not None and "vx" in st else tuple(eng.env.storm_motion)
        old = (z.x, z.y, float(z.box_max), getattr(z, "twin_floor", None), getattr(z, "anchor", None))
        z.anchor = (mx, my, float(eng.t), vx, vy)
        z.twin_floor = need_km
        z.box_max = max(float(z.box_max), need_km)
        z._pin(mx, my)
        ok = abs(z.size_km - need_km) <= 0.05 * need_km
        if not ok:
            try:
                ok = bool(eng.tornado_resize(need_km, z.id))
            except (ValueError, AttributeError):
                ok = False
        if not ok:                                # (no room for the bigger box: as it was)
            z.x, z.y = old[0], old[1]
            z.box_max, z.twin_floor, z.anchor = old[2], old[3], old[4]
            z._pin(old[0], old[1])
            return False
        return True

    def _az_twin_update(self, z, rec, tw, vs, st, t: float, usual: float) -> None:
        """A zoom holding twins: each vortex matched to the nearest seen now (AZ_TWIN_MATCH), the box kept between
        them and sized for both; one gone AZ_TOR_HOLD (or the two merged, or apart past AZ_TWIN_BOX): back to its
        usual box on the one left -- with the other on a companion zoom if they went too far apart."""
        eng = self.engine

        def match(xy):
            m = min(vs, key=lambda v: math.hypot(v[0] - xy[0], v[1] - xy[1]), default=None)
            return m if m is not None and math.hypot(m[0] - xy[0], m[1] - xy[1]) <= AZ_TWIN_MATCH else None
        mp, ms = match(tw["p"]), match(tw["s"])
        if mp is not None and ms is not None and mp is ms:          # (the same vortex for both: the nearer keeps it)
            if math.hypot(mp[0] - tw["p"][0], mp[1] - tw["p"][1]) <= math.hypot(ms[0] - tw["s"][0], ms[1] - tw["s"][1]):
                ms = None
            else:
                mp = None
        if mp is not None:
            tw["p"], tw["pt"] = mp[:2], t
        if ms is not None:
            tw["s"], tw["st"] = ms[:2], t
        sep = math.hypot(tw["s"][0] - tw["p"][0], tw["s"][1] - tw["p"][1])
        need = max(usual, (sep + 2.0 * AZ_TWIN_MARGIN) / 1000.0)
        gone_p, gone_s = t - tw["pt"] > AZ_TOR_HOLD, t - tw["st"] > AZ_TOR_HOLD
        why = None
        if gone_s:
            why, keep = "its second vortex is gone", tw["p"]
        elif gone_p:
            why, keep = "its first vortex is gone: on the newer one now (a cyclic supercell's handoff)", tw["s"]
        elif sep < AZ_TWIN_SEP * 0.6:
            why, keep = "the two vortices merged", (0.5 * (tw["p"][0] + tw["s"][0]), 0.5 * (tw["p"][1] + tw["s"][1]))
        elif need > AZ_TWIN_BOX * usual:
            why, keep = f"they are {sep / 1000:.1f} km apart now: a companion zoom on the second", tw["p"]
        if why is None:
            if abs(need - z.size_km) > 0.08 * z.size_km or math.hypot(z.x - 0.5 * (tw["p"][0] + tw["s"][0]),
                                                                       z.y - 0.5 * (tw["p"][1] + tw["s"][1])) > 800.0:
                self._az_twin_place(z, tw["p"], tw["s"], st, need)
            return
        far = tw["s"]
        z.twin, z.anchor, z.twin_floor = None, None, None
        z.box_max = max(tw["box0"], usual)
        z.recentre(*keep)
        if z.size_km > z.box_max * 1.02:
            try:
                eng.tornado_resize(z.box_max, z.id)
            except (ValueError, AttributeError):
                pass
        eng.note("nest", f"auto tornado zoom #{z.id} back to one vortex: {why}")
        if self.gov is not None:
            self.gov.outside_change()
        self._frame_now = True
        if why.startswith("they are"):
            from .engine import MAX_ZOOMS
            if len(eng.zooms) < MAX_ZOOMS:
                self._az_companion(z.id, rec, (far[0], far[1], tw.get("kind", "meso"), 0.0), st, t,
                                   self.settings.get("auto_zoom") or {}, "twin")

    def _az_spot(self, x: float, y: float, tornado: bool):
        """Where one more zoom on ground point (x, y) goes, (x, y, its own snap in km or None: as usual) -- None when it
        would land on a vortex a zoom is on already.  It goes onto the rotation nearest the point: the strongest
        within reach is often the neighbour's, and a companion put on a storm's second mesocyclone went 3 km over onto
        the vortex of the companion beside it, two zooms on one spot.  ``tornado``: a tornado is at (x, y), so a
        rotation over 1 km off is another one, and it goes where it was asked to."""
        from . import tornado as tz
        eng = self.engine
        if not eng.zooms:
            return x, y, None
        a = eng.tornado_aim(x, y, tz.SNAP_KM)
        if a["kind"] is None:
            return x, y, 0.0
        for z in eng.zooms:
            f = getattr(z, "found", None)
            if self._az_in_box(z, a["x"], a["y"], AZ_TWIN_MARGIN) or (
                    f is not None and math.hypot(f[3] - a["x"], f[4] - a["y"]) < AZ_TWIN_SEP):
                return (x, y, 0.0) if tornado and math.hypot(a["x"] - x, a["y"] - y) > 1000.0 else None
        return a["x"], a["y"], 0.0

    def _az_companion(self, zid: int, rec: dict, v, st, t: float, az: dict, what: str) -> None:
        """A companion zoom on vortex ``v`` (x, y, kind, strength) of zoom ``zid``'s storm: built up from the auto
        zoom's first detail on a mesocyclone, at the detail on a tornado; not counted against "storms at once"."""
        from . import tornado as tz
        eng = self.engine
        if any(d[3] == rec["storm"] and d[2] > t for d in self._az_declined):
            return                                # (you took a zoom off this storm: not put on again at the next look)
        # one more zoom a storm, for its second mesocyclone: a storm's peaks come and go, and each new one got a zoom of
        # its own (three at once on one storm, the run at half speed).  A tornado always gets one
        if v[2] != "tornado" and any(r.get("companion") == zid for r in self._az_zooms.values()):
            return
        spot = self._az_spot(float(v[0]), float(v[1]), v[2] == "tornado")
        if spot is None:                          # (a zoom is on that vortex already: looked at again at the next look)
            return
        detail = str(az.get("detail") or "ultra")
        if detail not in tz.DETAIL or detail in ("pc10", "pc1"):
            detail = "ultra"
        detail = self._az_affordable(detail)
        start = self._az_builds(az, detail) if v[2] != "tornado" else None
        put = start or detail
        size = float(az.get("size_km") or tz.DETAIL[detail][2]) * (tz.DETAIL[put][2] / tz.DETAIL[detail][2])
        try:
            z2 = eng.tornado_box(spot[0], spot[1], size, put, snap_km=spot[2], add=True)
        except ValueError as exc:
            eng.note("nest", f"auto tornado zoom: no companion on storm #{rec['storm']}'s {what}: {exc}")
            return
        r2 = {"storm": rec["storm"], "born": t, "alive": t, "seen": t, "companion": zid, "vortex_t": t}
        if v[2] == "tornado":
            r2["genesis"] = True
            z2._tor_t, z2._tor_xy = float(t), (float(v[0]), float(v[1]))
        if start:
            r2["build"] = {"from": start}
            z2.build_cap = start
        self._az_zooms[z2.id] = r2
        if self.gov is not None:
            self.gov.allowed = max(self.gov.allowed, len({r["storm"] for r in self._az_zooms.values()}))
            self.gov.outside_change()
        self._frame_now = True
        eng.note("nest", f"auto tornado zoom #{z2.id} on storm #{rec['storm']}'s {what} ({put}), a companion of "
                         f"zoom #{zid}" + (f"; building up to {detail}" if start else ""))

    def _az_covered(self, s) -> bool:
        """Is a zoom (yours or the auto zoom's) on warnings' storm ``s`` already: one within AZ_TOR_NEAR of its tornado,
        or within AZ_SAME of its centre and AZ_SAME_ROT of its rotation, or one of the auto zoom's own on it."""
        eng = self.engine
        if any(r["storm"] == s["storm"] for r in self._az_zooms.values()):
            return True
        if s.get("tornado") and "tx" in s:
            return any(self._az_in_box(z, s["tx"], s["ty"]) for z in eng.zooms)
        rx, ry = s.get("rx", s["x"]), s.get("ry", s["y"])
        return any(math.hypot(z.x - s["x"], z.y - s["y"]) < AZ_SAME and math.hypot(z.x - rx, z.y - ry) < AZ_SAME_ROT
                   for z in eng.zooms)

    def _az_tornado_first(self, az: dict, storms: list, t: float, mine: int, want: int) -> bool:
        """A tornado the radar finds (sim.tornadoes, seen AZ_TOR_SEEN) that no zoom is within AZ_TOR_NEAR of: a zoom
        onto it now -- whatever the speed target's hold, the cooldown or the warnings' storms (a storm followed under
        10 minutes, or renamed in a merge, is not listed: its tornado was never zoomed on).  At the zoom limit, the
        auto zoom's own least important zoom without a tornado in it makes way.  True if it acted (or could not)."""
        from . import tornado as tz
        from .engine import MAX_ZOOMS
        eng = self.engine
        self._az_declined = [d for d in self._az_declined if d[2] > t]
        declined = lambda x, y: any(math.hypot(x - dx_, y - dy_) < 15000.0 for dx_, dy_, _, _ in self._az_declined)
        cands = []
        for c in getattr(self.tornadoes, "items", None) or []:
            if not getattr(c, "found", False) or getattr(c, "seen", 0.0) < AZ_TOR_SEEN:
                continue
            if any(self._az_in_box(z, c.x, c.y) for z in eng.zooms) or declined(c.x, c.y):
                continue
            cands.append(c)
        for s in storms:                          # (the warnings' own tornado flag: a tornado they confirmed)
            if any(d[3] == s["storm"] for d in self._az_declined) or (s.get("tornado") and "tx" in s and declined(s["tx"], s["ty"])):
                continue
            if s.get("tornado") and "tx" in s and not self._az_covered(s) and not any(
                    math.hypot(c.x - s["tx"], c.y - s["ty"]) < AZ_TOR_NEAR for c in cands):
                cands.append(type("C", (), {"x": float(s["tx"]), "y": float(s["ty"]), "vrot": float(s["vrot"]),
                                            "seen": AZ_TOR_SEEN, "found": True})())
        if not cands:
            return False
        c = max(cands, key=lambda q: (float(getattr(q, "vrot", 0.0) or 0.0), getattr(q, "seen", 0.0)))
        # its storm: the warnings' nearest (their id: the zoom then follows it like any of its own), else the nearest
        # storm track's
        st = min(storms, key=lambda s: math.hypot(s["x"] - c.x, s["y"] - c.y), default=None)
        if st is not None and math.hypot(st["x"] - c.x, st["y"] - c.y) <= 20000.0:
            sid = st["storm"]
        else:
            tr = min(eng.tracks.live, key=lambda q: math.hypot(q.last[1] - c.x, q.last[2] - c.y), default=None)
            sid = tr.id if tr is not None and math.hypot(tr.last[1] - c.x, tr.last[2] - c.y) <= 20000.0 else f"at {c.x / 1000:.0f},{c.y / 1000:.0f} km"
        if mine >= want or len(eng.zooms) >= MAX_ZOOMS:
            zs = {z.id: z for z in eng.zooms}
            spare = [zid for zid in self._az_zooms if zid in zs and not self._zoom_tornado(zs[zid], t)[0]]
            if not spare and getattr(c, "found", False):
                # a tornado the radar confirms outranks one only a zoom's own grid sees
                spare = [zid for zid in self._az_zooms if zid in zs and not self._zoom_tornado(zs[zid], t, True)[0]]
            if not spare:
                self._az_status = (f"a tornado at {c.x / 1000:.0f}, {c.y / 1000:.0f} km with no zoom on it: every "
                                   f"zoom is on a tornado already (max {want}; raise it to zoom on more)")
                return True
            zid = min(spare, key=lambda q: (self.zoom_importance(q), -q))
            old = self._az_zooms.pop(zid)
            eng.tornado_clear(zid)
            eng.note("nest", f"auto tornado zoom #{zid} off storm #{old['storm']} (no tornado in it) for a tornado on "
                             f"the ground with no zoom on it")
        detail = str(az.get("detail") or "ultra")
        if detail not in tz.DETAIL or detail in ("pc10", "pc1"):
            detail = "ultra"
        detail = self._az_affordable(detail)
        size = float(az.get("size_km") or tz.DETAIL[detail][2])
        spot = self._az_spot(float(c.x), float(c.y), True) or (float(c.x), float(c.y), None)
        try:
            z = eng.tornado_box(spot[0], spot[1], size, detail, snap_km=spot[2], core=bool(az.get("core")) and not eng.zooms,
                                core_dx=az.get("core_dx"), core_km=az.get("core_km"), add=bool(eng.zooms))
        except ValueError as exc:
            eng.note("nest", f"auto tornado zoom could not go on the tornado at {c.x / 1000:.0f}, {c.y / 1000:.0f} km: "
                             f"{exc}")
            self._az_status = "a tornado with no zoom on it: no room for one (see the Log)"
            return True
        self._az_zooms[z.id] = {"storm": sid, "born": t, "alive": t, "genesis": True, "seen": t}
        z._tor_t, z._tor_xy = float(t), (float(c.x), float(c.y))          # (its tornado's hold starts now)
        if getattr(c, "found", False):
            z._tor_radar_t = float(t)
        self._az_skip.pop(sid, None)
        if self.gov is not None:                  # (the speed target counts it: it is not taken off again)
            self.gov.allowed = max(self.gov.allowed, len(self._az_zooms))
            self.gov._apply_auto()
            self.gov.outside_change()
        self._frame_now = True
        self._time_left = 6
        on = ", ".join(f"#{r['storm']}" for r in self._az_zooms.values())
        self._az_status = f"on storm{'s' if len(self._az_zooms) > 1 else ''} {on}: a tornado is on the ground"
        held = " (past the speed target's hold)" if az.get("hold") else ""
        where = f"storm #{sid}" if not isinstance(sid, str) else f"a tornado {sid} (no storm listed there yet)"
        eng.note("nest", f"auto tornado zoom #{z.id} on {where} ({z.detail}): a tornado is on the ground with no "
                         f"zoom on it{held}")
        return True

    def _regrid(self, factor: int) -> dict:
        """The run's grid ``factor`` (2) times coarser or (-2) twice finer (Engine.regrid), with what the run keeps on
        it: the auto zoom's own zooms (their new ids), the next frame."""
        out = self.engine.regrid(factor)
        ids = out.get("zooms") or {}
        self._az_zooms = {ids[k]: v for k, v in self._az_zooms.items() if k in ids}
        self.settings["grid_now"] = out["dx"]
        self._frame_now = True
        return out

    def _az_weak(self, rec: dict, z, st: dict, gx: float, gy: float, t: float) -> bool:
        """Has auto zoom ``z`` been on a very weak spin (AZ_WEAK_*) all of AZ_WEAK_FOR s, with its storm ``st``'s own
        rotation, at (gx, gy), clearly stronger?  Called on every look with no tornado in it; any doubt is a no."""
        from . import tornado as tz
        since = rec.get("weak")
        if since is not None and since > t:            # (the run went back)
            since = None
        pts = [p for p in z.track if len(p) > 5 and t - AZ_WEAK_FOR <= p[0] <= t
               and p[0] >= (t - 5.0 * tz.FOLLOW_EVERY if since is None else since)]
        ok = (bool(pts) and t - pts[-1][0] <= 5.0 * tz.FOLLOW_EVERY
              and (st["tornado"] or st["vrot"] >= AZ_KEEP_VROT)
              and t - (getattr(z, "_tor_t", None) or -math.inf) > AZ_WEAK_FOR
              and all(p[5] < AZ_WEAK_WIND and p[3] > -AZ_WEAK_DP for p in pts))
        if ok:
            now, spin = tz.compare_spin(z.patches(), (gx, gy), (z.x, z.y))
            ok = now is not None and now >= AZ_WEAK_BETTER * spin
        if not ok or since is None:
            rec["weak"] = t if ok else None
            return False
        if t - since < AZ_WEAK_FOR:
            return False
        mid = t - 0.5 * AZ_WEAK_FOR
        a, b = [p for p in pts if p[0] < mid], [p for p in pts if p[0] >= mid]
        if len(a) < 5 or len(b) < 5:
            return False
        if any(sum(p[k] for p in b) / len(b) > AZ_WEAK_RISE * sum(p[k] for p in a) / len(a) for k in (4, 5)):
            rec["weak"] = t                            # (getting stronger: it may yet become a tornado)
            return False
        return True

    def _own_tornado(self, z, t: float):
        """A tornado on zoom ``z``'s own finest grid: its vortex at EF0 near the ground (tornado.CORE_ON_WIND), as
        tight as the vortex core's (CORE_ON_ZETA) and AZ_OWN_DP hPa down, on two of its looks in a row within
        AZ_TOR_RECENT -- the wind alone counted a mesocyclone's 30-40 m/s gusts (1 hPa down) as a tornado, and held
        the only auto zoom there while two EF2s the radar found went without one.  Where it is, or None."""
        from . import tornado as tz
        tr = [p for p in (getattr(z, "track", None) or [])[-3:] if len(p) > 5 and t - p[0] <= AZ_TOR_RECENT]
        ok = [p[5] >= tz.CORE_ON_WIND and p[4] >= tz.CORE_ON_ZETA and p[3] <= -AZ_OWN_DP for p in tr]
        if any(a and b for a, b in zip(ok, ok[1:])):
            return (float(tr[-1][1]), float(tr[-1][2]))
        return None

    def _zoom_tornado(self, z, t: float, radar_only: bool = False):
        """Is there a tornado in tornado zoom ``z`` now: one the radar finds (sim.tornadoes, found now) within
        AZ_TOR_NEAR of it, or (unless ``radar_only``) one on its own finest grid (_own_tornado)?  (yes or no, where
        the tornado is or None)."""
        best = None
        for c in getattr(self.tornadoes, "items", None) or []:
            if getattr(c, "found", False):
                d = math.hypot(c.x - z.x, c.y - z.y)
                if d <= AZ_TOR_NEAR and (best is None or d < best[0]):
                    best = (d, (float(c.x), float(c.y)))
        if best is not None:
            z._tor_radar_t = z._tor_t = float(t)
            z._tor_xy = best[1]
            return True, best[1]
        own = None if radar_only else self._own_tornado(z, t)
        if own is not None:
            z._tor_t = float(t)
            z._tor_xy = own
            return True, own
        # (held AZ_TOR_HOLD after it was last seen: the radar's tornado detection drops a tornado for a refresh now
        # and then, and the zoom on it was taken for one with none -- swapped onto another tornado and back every
        # minute or two, each time rebuilt, and taken off by the speed target)
        seen = getattr(z, "_tor_radar_t" if radar_only else "_tor_t", None)
        if seen is not None and 0.0 <= float(t) - seen <= AZ_TOR_HOLD:
            return True, getattr(z, "_tor_xy", None)
        return False, None

    def zoom_importance(self, zid: int) -> float:
        """How much tornado zoom ``zid`` matters, for the speed target's share of the time (speedgov.py): one put on
        by hand 4 (your choice), else its storm's -- a tornado on the ground 3, genesis imminent by the auto zoom's
        trend 2, else its low-level rotation as a fraction of tornado strength (0-1)."""
        rec = (self._az_zooms or {}).get(zid)
        if rec is None:
            return 4.0
        z = next((q for q in self.engine.zooms if q.id == zid), None)
        if z is not None and getattr(z, "pinned", False):
            return 4.0                            # (set by hand)
        if z is not None and self._zoom_tornado(z, float(self.engine.t))[0]:
            return 3.0                            # (a tornado in it, whatever the warnings' storms say)
        storms = getattr(self.warnings, "last_storms", None) or []
        st = next((s for s in storms if s["storm"] == rec["storm"]), None)
        if st is None:
            return 0.0
        tvs = float(rd.TVS_VROT)
        if st.get("tornado"):
            return 3.0
        vrot = float(st.get("vrot") or 0.0)
        if vrot >= tvs:
            return 2.5
        az = self.settings.get("auto_zoom") or {}
        lead = AZ_LEAD.get(str(az.get("sensitivity") or "normal"), AZ_LEAD["normal"])
        eta, _ = az_genesis_eta(self._az_hist.get(st["storm"], ()), float(getattr(self.warnings, "last_t", 0.0) or 0.0),
                                vrot, tvs)
        if eta is not None and eta <= 2.0 * lead:
            return 2.0
        return min(max(vrot / tvs, 0.0), 1.0)

    def _realtime_on(self) -> bool:
        return bool(self.gov is not None and getattr(self.gov, "rt", False))

    def _set_realtime(self, on: bool, paced=None, fast=None) -> None:
        """Real-time chase on: the speed target at 1x (started if it was off) in its real-time mode, storm-paced or not
        (``paced``, ``fast``: None keeps them); off: back to what it was before (the speed target off again if this
        started it, the earlier speed cap)."""
        rc = dict(DEFAULT_SETTINGS["realtime_chase"], **(self.settings.get("realtime_chase") or {}))
        rc["on"] = on
        if paced is not None:
            rc["paced"] = bool(paced)
        if fast is not None and float(fast or 0) > 1.0:
            rc["fast"] = float(fast)
        self.settings["realtime_chase"] = rc
        if on == self._realtime_on():
            if on:
                self._set_paced(bool(rc.get("paced")), rc.get("fast"))
            return
        if on:
            self._rt_prev = {"gov": self.gov is not None,
                             "limit": float(self.settings.get("speed_limit", 0.0) or 0.0),
                             "target": self.gov.target if self.gov is not None else None}
            cfg = dict(self.settings.get("speed_target") or DEFAULT_SETTINGS["speed_target"], on=True, speed=1.0)
            self.settings["speed_target"] = cfg
            if self.gov is None:
                self._start_governor(1.0, cfg)
            self.gov.set_realtime(True)
            self.settings["speed_limit"] = 1.0
            self._lim_reset = True
            self.rt_lag = 0.0
            self._set_paced(bool(rc.get("paced")), rc.get("fast"))
            return
        self._pacer = None
        prev, self._rt_prev = self._rt_prev or {"gov": True, "limit": 1.0, "target": 1.0}, None
        if self.gov is not None:
            self.gov.set_realtime(False)
        self.rt_lag = 0.0
        if not prev.get("gov"):
            self.gov = None
            self.settings["speed_target"] = dict(self.settings.get("speed_target") or {}, on=False)
            self.settings["speed_limit"] = float(prev.get("limit") or 0.0)
            self._lim_reset = True
            self.engine.note("speed", "real-time chase off: the speed target off again, the run's speed cap "
                                      + (f"{self.settings['speed_limit']:g}x" if self.settings["speed_limit"] else "off")
                                      + " (the grid and the zooms stay as they are)")
        elif prev.get("target") and abs(float(prev["target"]) - 1.0) > 1e-9:
            self.gov.retarget(float(prev["target"]))
            self.settings["speed_limit"] = self.gov.target
            self._lim_reset = True

    def _set_paced(self, on: bool, fast=None) -> None:
        """Storm-paced real-time chase on (stormpace.StormPace: the speed cap from the storms' stage) or off (1x)."""
        from .stormpace import FAST_DEFAULT, StormPace
        fast = float(fast or FAST_DEFAULT)
        if not on:
            if self._pacer is not None:
                self._pacer = None
                self.settings["speed_limit"] = 1.0
                self._lim_reset = True
                self.engine.note("speed", "real-time chase: storm pacing off, the run held at 1x")
            return
        if self._pacer is None:
            self._pacer = StormPace(fast)
            self._pace_storms(force=True)
            self.engine.note("speed", f"real-time chase, storm-paced: up to {fast:g}x while the storms grow, slowing "
                                      f"as they mature, 1x just before tornadogenesis (now {self._pacer.pace:g}x: "
                                      f"{self._pacer.stage()})")
        elif abs(self._pacer.fast - fast) > 1e-9:
            self._pacer.fast = fast
            self._pace_storms(force=True)

    def _pace_storms(self, force: bool = False) -> None:
        """Storm-paced time: at each look of the warnings, the speed cap from the readiest storm (stormpace.py)."""
        p = self._pacer
        if p is None or not self._realtime_on():
            return
        wc = getattr(self, "warnings", None)
        t = getattr(wc, "last_t", None)
        if t is not None and (force or t != p.t):
            az = self.settings.get("auto_zoom") or {}
            lead = AZ_LEAD.get(str(az.get("sensitivity") or "normal"), AZ_LEAD["normal"])
            old_stage = p.stage()
            p.update(list(getattr(wc, "last_storms", None) or []), self._az_hist, float(t), self.storm_scale, lead,
                     float(rd.TVS_VROT), AZ_AGE, AZ_W, AZ_MIN_FRAC, az_genesis_eta)
            if p.stage() != old_stage and not force:
                self.engine.note("speed", f"storm-paced: {p.stage()}"
                                          + (f" (storm #{p.storm})" if p.storm is not None else "") + f": {p.pace:g}x")
        if abs(float(self.settings.get("speed_limit", 0.0) or 0.0) - p.pace) > 1e-9:
            self.settings["speed_limit"] = p.pace     # (the pacer notices the change and starts its clock again)

    def _start_governor(self, speed: float, cfg: dict) -> None:
        """A speed target on: the run capped at it, and speedgov.SpeedGovernor keeping the zooms to it."""
        from .speedgov import SpeedGovernor
        self.gov = SpeedGovernor(self, speed, str(cfg.get("max_detail") or "ultra"))
        self.settings["speed_limit"] = speed
        self._lim_reset = True
        self.gov.start()

    def _dynamic_drylines(self) -> list:
        if self.synoptic is not None:            # a chase day's own dryline (chaseday.py), else none
            b = getattr(self.synoptic, "dl_boundary", None)
            return [b] if b is not None else []
        return [b for b in self.boundaries if getattr(b, "_bl", None) is not None]

    def dryline_sky(self, X, Y, zv):
        """The dynamic drylines' boundary-layer cumulus on ground points X, Y and heights zv (dryline.sky_cloud),
        or None: kept SKY_EVERY s of model time per box (the 3-D view and chase mode ask about once a second)."""
        bounds = self._dynamic_drylines()
        if not bounds or self.engine is None:
            return None
        t = float(self.engine.t)
        key = (float(X[0, 0]), float(X[0, -1]), float(Y[0, 0]), float(Y[-1, 0]), X.shape, len(zv),
               math.floor(t / SKY_EVERY))
        if key in self._sky_cache:
            self._sky_cache.move_to_end(key)
            return self._sky_cache[key]
        z = np.asarray(self.env.z_h, float)
        flow = (float(np.interp(1500.0, z, self.env.u_ground)), float(np.interp(1500.0, z, self.env.v_ground)))
        try:
            q = dl.sky_cloud(bounds, t, X, Y, zv, flow)
        except Exception as exc:                # never take the 3-D view down with it
            self.engine.note("boundary", f"dryline cumulus skipped: {exc}")
            q = None
        self._sky_cache[key] = q
        while len(self._sky_cache) > 6:
            self._sky_cache.popitem(last=False)
        return q

    def dryline_near(self, x: float, y: float) -> dict | None:
        """The nearest dynamic dryline to (x, y) m: how far ahead of it (km, + on the moist side), its motion and
        its sides' air (dryline.DrylineDay.summary)."""
        t = float(self.engine.t) if self.engine is not None else 0.0
        best = None
        for b in self._dynamic_drylines():
            P = b.points_at(t)
            if len(P) < 2:
                continue
            d, over, along = signed_distance(P, np.array([x]), np.array([y]))
            ahead = -(float(d[0]) * b.side + float(np.ravel(b.bulge(along, t))[0]))
            if over[0] > 50000.0:
                continue
            if best is None or abs(ahead) < abs(best["ahead_km"] * 1000.0):
                best = dict(b._bl.summary(t), id=b.id, ahead_km=round(ahead / 1000.0, 1),
                            heading=float(b.heading), ready=round(max((q[2] for q in b._bl.ready), default=0.0), 2))
        return best

    def _dryline_json(self) -> list:
        """The dynamic drylines now, for the page: where they are (bulges and all, every ~5 km), their towers about
        to go up and what their two sides are doing."""
        t = float(self.engine.t) if self.engine is not None else 0.0
        out = []
        for b in self._dynamic_drylines():
            P = b.points_at(t)
            if len(P) < 2:
                continue
            seg = np.hypot(*np.diff(P, axis=0).T)
            Lb = float(seg.sum())
            n = max(2, int(Lb / 5000.0) + 1)
            pts = []
            for s in np.linspace(0.0, Lb, n):
                pt, nl = self._point_on(P, float(s))
                off = float(np.ravel(b.bulge(np.array([s]), t))[0])
                pts.append([round(float(pt[0] - b.side * nl[0] * off)), round(float(pt[1] - b.side * nl[1] * off))])
            out.append(dict(b._bl.summary(t), id=b.id, points=pts, side=b.side, heading=float(b.heading),
                            ready=round(max((q[2] for q in b._bl.ready), default=0.0), 2),
                            towers=[[round(x), round(y), round(tf - t), round(m, 2)] for x, y, tf, m in b._bl.towers
                                    if tf > t - 600.0]))
        return out

    def _latch_step(self) -> None:
        """Storms latch onto boundaries: every LATCH_EVERY s each deep updraft (LATCH_W m/s) ahead of a
        boundary within LATCH_AHEAD (or up to one zone half-width behind it) gets a short, shallow lifting
        push (0.5-1.7 km, 5 m/s) where the boundary's convergence is, abeam of it and ~6 km downstream along
        the boundary, moving with the boundary plus the storm's motion along it.  New updraft keeps growing
        on the boundary side, so the storm turns to ride the boundary instead of leaving it, ingesting the
        backed, strongly sheared low-level air there.  The finished pushes are dropped from the run's list.
        In synoptic / ERA5 / HRRR runs only established storms latch (LATCH_W_STORM, LATCH_AGE), strongest first,
        at most the run's max storms at once, never an updraft a push itself set off, and none further than
        LATCH_BEHIND behind the boundary."""
        eng = self.engine
        bounds = self.syn_boundaries if self.synoptic is not None else self.boundaries
        if eng.t < self._next_latch or not bounds:
            return
        self._next_latch = eng.t + LATCH_EVERY
        eng.starts[:] = [s for s in eng.starts if s.why != "latch" or s.t1 > eng.t]
        self._latch_sites = [q for q in self._latch_sites if eng.t - q[0] < LATCH_CHILD_S + 600.0]
        # at most as many pushes at once as the storms the run allows at once (synoptic mode's max storms)
        cap = int(self._syn_cfg().get("max_storms", 10)) if self.synoptic is not None else 10 ** 6
        n = sum(1 for s in eng.starts if s.why == "latch")
        for tr in sorted(eng.tracks.live, key=lambda q: -q.last[3]):
            _, x, y, w = tr.last
            if w < (LATCH_W_STORM if self.synoptic is not None else LATCH_W) * self.storm_scale(x, y) or n >= cap:
                continue
            if eng.t - tr.born < LATCH_AGE and self.synoptic is not None:
                continue
            bt, bx, by = tr.pts[0][:3]
            if any(q[3] != tr.id and 0.0 <= bt - q[0] <= LATCH_CHILD_S
                   and math.hypot(bx - q[1], by - q[2]) <= LATCH_CHILD_KM * 1000.0 for q in self._latch_sites):
                continue                                  # born from a push: no pushes of its own
            best = None
            for b in bounds:
                if not getattr(b, "latch", True):       # its storms are left to move off it on their own
                    continue
                P = b.points_at(eng.t)
                if len(P) < 2:
                    continue
                d, over, along, nx, ny = signed_distance(P, np.array([x]), np.array([y]), normal=True)
                if over[0] > 0:
                    continue
                ahead = -(d[0] * b.side + float(b.bulge(along[0], eng.t)))
                if -min(b.hw, LATCH_BEHIND) <= ahead <= LATCH_AHEAD and (best is None or abs(ahead) < abs(best[1])):
                    best = (b, ahead, along[0], np.array([nx[0], ny[0]]))
            if best is None:
                continue
            b, ahead, s, nl = best
            tang = np.array([nl[1], -nl[0]])
            sv = np.asarray(tr.velocity(self.env.storm_motion))
            along_v = float(sv @ tang)
            warm = -b.side * nl
            lead = math.copysign(6000.0, along_v) if abs(along_v) > 1.0 else 0.0
            # toward the boundary, at most 8 km from the updraft: it draws the storm in rather than starting another
            px, py = np.array([x, y]) - warm * float(np.clip(ahead - (0.3 * b.hw + 1500.0), -8000.0, 8000.0)) + tang * lead
            vx, vy = np.asarray(b.velocity_at(eng.t)) + along_v * tang
            s0 = StormStart(x=float(px), y=float(py), t0=eng.t, kind="nudge", radius=5000.0, strength=5.0,
                            zc=1100.0, depth=600.0, duration=LATCH_EVERY + 60.0, ramp=60.0,
                            vx=float(vx), vy=float(vy), why="latch")
            s0.id = eng._next_start_id
            eng._next_start_id += 1
            eng.starts.append(s0)
            self._latch_sites.append((eng.t, float(px), float(py), tr.id))
            n += 1

    def _line_chance(self, b, P, t) -> float:
        """How likely a boundary's next storms come up as a squall line rather than separate cells.
        Its mode "line" / "cells" says so; "auto" follows Dial et al. (2010) and Bluestein & Weisman
        (2000): cells stay discrete when the 0-6 km shear crosses the boundary and the storms move
        off it into the warm sector, and grow into a line when the shear runs along it (under
        ~10 m/s across it) or the boundary keeps up with them."""
        mode = getattr(b, "mode", "auto") or "auto"
        if mode in ("line", "cells"):
            return 1.0 if mode == "line" else 0.0
        z = np.asarray(self.env.z_h)
        k6 = min(int(np.searchsorted(z, 6000.0)), len(z) - 1)
        shear = np.array([float(self.env.u_ground[k6] - self.env.u_ground[0]),
                          float(self.env.v_ground[k6] - self.env.v_ground[0])])
        d = P[-1] - P[0]
        d = d / max(float(np.hypot(*d)), 1.0)
        warm = -b.side * np.array([-d[1], d[0]])            # toward the warm side
        across = abs(float(shear @ warm))
        away = float((np.asarray(self._motion("rm")) - np.asarray(b.velocity_at(t))) @ warm)
        p = min(max((LINE_ACROSS + 5.0 - across) / 10.0, 0.0), 1.0)
        if away < LINE_AWAY:                                # the boundary keeps up with its storms
            p = max(p, min(1.0, 0.5 + 0.1 * (LINE_AWAY - away)))
        return p

    def _fire_line(self, b, P, L, area, am, spacing=LINE_SPACING) -> bool:
        """A squall line: a 60-140 km stretch of the boundary goes up at once, as starts every
        7-10 km just ahead of it (broken-line formation, Bluestein & Jain 1985) whose cold pools
        join before the cells can separate.  They move with the boundary plus the mean wind along
        it, not as right movers, so the line stays on its forcing."""
        eng, r = self.engine, self._rng
        seg = min(L, r.uniform(*LINE_LENGTH))
        s0 = r.uniform(0.0, max(L - seg, 0.0))
        mean, bv = np.asarray(self._motion("mean")), np.asarray(b.velocity_at(eng.t))
        ao = self._auto()
        push = float(ao.get("push", 10.0)) if ao.get("on") else 10.0
        why = f"{b.to_json()['label'].lower()} #{b.id} line"
        n, s = 0, s0 + r.uniform(0.0, spacing[0])
        while s <= s0 + seg:
            pt, nl = self._point_on(P, s)
            x, y = pt - b.side * nl * (r.uniform(0.2, 0.6) * b.hw + 2000.0 - float(b.bulge(s, eng.t)))
            s += r.uniform(*spacing)
            if area is not None and not (area[0] <= x <= area[2] and area[1] <= y <= area[3]):
                continue
            if am is not None and float(am.weight(np.array([x]), np.array([y]), eng.t)[0]) > 0.25:
                continue
            if self._storm_near(x, y, 0.8 * spacing[0], echo=False):
                continue
            tang = np.array([nl[1], -nl[0]])
            vx, vy = bv + float(mean @ tang) * tang
            ramp = r.uniform(300, 600)
            zc, dp = ((1200, 1700), (1200, 1600)) if CLASSIC_STARTS else ((1000, 1500), (1000, 1400))
            if eng.add_start(StormStart(x=float(x), y=float(y), t0=eng.t + r.uniform(0, 480), kind="nudge",
                                        radius=r.uniform(5000, 7000), strength=push * r.uniform(0.8, 1.15),
                                        zc=r.uniform(*zc), depth=r.uniform(*dp),
                                        duration=ramp + r.uniform(600, 1100), ramp=ramp,
                                        vx=float(vx), vy=float(vy), why=why,
                                        **self._shape(math.atan2(tang[1], tang[0]), noise=(0.3, 0.6)))) is not None:
                n += 1
        if n:
            eng.note("boundary", f"a squall line ({n} cells over {seg / 1000:.0f} km) fired along {why[:-5]}")
        return n > 0

    # ------------------------------------------------------------ thread
    def start(self):
        if self._stop.is_set():
            return
        if self._thread is not None:
            self._pause.clear()
            return
        self._thread = threading.Thread(target=self._run, name="arhtmodelviewer-sim", daemon=True)
        self._thread.start()

    def pause(self):
        self._pause.set()

    def resume(self):
        self._pause.clear()

    def request_stop(self):
        """Signal the worker without waiting on its lock, device or file writers."""
        self._stop.set()
        if self._thread is None and self.status not in ("error", "stopped"):
            self.status = "stopped"

    @property
    def stopping(self):
        return self._stop.is_set() and self._thread is not None and self._thread.is_alive()

    def _checkpoint(self):
        if self._stop.is_set():
            raise _RunStopped()

    def stop(self):
        self.request_stop()
        if self._thread is not None:
            self._thread.join(timeout=30)

    def release_gpu(self) -> bool:
        """Drop a stopped run's GPU arrays (its patches, reference column and checkpoints) so
        the next run's memory budget sees them free.  False while the run is still stepping."""
        if self._thread is not None and self._thread.is_alive():
            return False
        self.engine = None
        return True

    def _run(self):
        from .cpucores import prefer_fast
        from .engine import _out_of_memory
        prefer_fast()                         # this thread queues the GPU's work: not on a slow (E) core
        fields_cache = {}
        faulted = False
        oom_times = []
        try:
            self._checkpoint()
            if self.engine is None:
                self.build()
            self._checkpoint()
            self.status = "running"
            self.wall_start = time.perf_counter()
            self._model0 = self.engine.t
            next_frame = self.engine.t
            fields_time = -1e9
            self._autosave_at = time.time() + AUTOSAVE_EVERY
            while not self._stop.is_set():
                self.heartbeat = time.time()
                if "arhtmodelviewer.metal.rt" in sys.modules and sys.modules["arhtmodelviewer.metal.rt"].GAVE_UP:
                    raise sys.modules["arhtmodelviewer.metal.rt"].MetalError(sys.modules["arhtmodelviewer.metal.rt"].GAVE_UP)      # (told to another thread)
                if self.heartbeat >= self._autosave_at:
                    self._autosave_at = self.heartbeat + AUTOSAVE_EVERY
                    self._autosave()
                while True:
                    self._checkpoint()
                    try:
                        name, kw = self.cmds.get_nowait()
                    except queue.Empty:
                        break
                    try:
                        self._handle(name, kw)
                    except Exception as exc:  # a bad command must not kill the run
                        self.engine.note("error", f"{name}: {exc}")
                try:
                    self._gpu_mode()              # maximum GPU memory unless this PC's chase page is open
                except Exception as exc:          # noqa: BLE001 (never worth the run)
                    log.warning("GPU usage switch: %s", exc)
                if self._pause.is_set():
                    self.status = "paused"
                    if self._stop.wait(0.05):
                        break
                    hold = self.display_t()          # (what is shown stays put: the buffer is kept)
                    self.wall_start = time.perf_counter()
                    self._model0 = hold
                    continue
                eng = self.engine
                if not eng.patches and not self._work_ahead():
                    # no storm and nothing scheduled: hold the clock instead of racing through
                    # empty hours (and empty radar volumes) until something is added
                    self.status = "waiting"
                    if self._stop.wait(0.1):
                        break
                    hold = self.display_t()
                    self.wall_start = time.perf_counter()
                    self._model0 = hold
                    continue
                self.status = "running"
                if _DEBUG_FAULT_AT is not None and eng.t >= _DEBUG_FAULT_AT:
                    _debug_gpu_fault()
                if not eng.patches:
                    time.sleep(0.01)      # nothing to compute yet: do not spin the GPU / CPU
                from .profiler import PROF
                PROF.skip()
                self._checkpoint()
                self._synoptic_prepare()  # the weather's own work, outside the lock the page reads under
                PROF.lap("sim/synoptic weather")
                self._checkpoint()
                self.lock.hand_over()     # the page's requests first (the 3-D view, the state), then the next step
                PROF.lap("sim/the page's requests (map, chase mode, 3-D view)")
                step_started = time.perf_counter()
                with self.lock:
                    stepping = True
                    timing = _DEBUG_TIMING and getattr(self, "_time_left", 0) > 0
                    if timing:
                        self._time_left -= 1
                        tw0 = time.perf_counter()
                    try:
                        self._checkpoint()
                        eng.step()
                        self._checkpoint()
                        PROF.lap("step/watchdog and the rest of the step")
                        PROF.step_done(eng.dt)
                        if self.gov is not None:
                            self.gov.on_step(eng)
                        if self._az_zooms:
                            try:
                                self._az_build_tick()
                            except Exception as exc:     # never stop the run over it
                                eng.note("nest", f"auto tornado zoom build-up skipped: {exc}")
                        self._checkpoint()
                        self._ef_step()
                        self._ow_step()
                        PROF.lap("sim/EF swaths")
                        if self.ra_on():
                            try:
                                self.tape.record()
                            except Exception as exc:     # never stop the run over it
                                eng.note("error", f"run-ahead recording: {exc}")
                            PROF.lap("sim/run-ahead recording (chase mode's volumes, air, lightning)")
                        if timing:
                            import cupy as _cp
                            _cp.cuda.Device().synchronize()
                            log.warning("timing: step %.2f s (dt %.2f s, %d nests)", time.perf_counter() - tw0,
                                        eng.dt, len(eng.nest_patches()))
                            tw0 = time.perf_counter()
                        if _DEBUG_OOM_AT and eng.t >= _DEBUG_OOM_AT[0]:
                            _DEBUG_OOM_AT.pop(0)
                            import cupy as cp
                            cp.empty(1 << 45, cp.uint8)          # a real cudaErrorMemoryAllocation, mid-step
                        stepping = False
                        live = {p.id for p in eng.patches + eng.nest_patches()}
                        if set(fields_cache) - live:
                            fields_cache = {k: v for k, v in fields_cache.items() if k in live}
                        if eng.t < fields_time:          # a watchdog rollback: those fields are from the discarded run
                            fields_cache, fields_time = {}, -1.0e9
                        self._zones_step()
                        self._boundaries_step()
                        self._latch_step()
                        self._warm_sector_step()
                        self._nudgers_step()
                        self._mergers_step()
                        self._checkpoint()
                        self._synoptic_step()
                        self._cyclones_step()
                        self._wild_step()
                        PROF.lap("sim/zones, boundaries, latching, nudgers, synoptic, cyclones")
                        if eng.patches and not (self._next_swath - SWATH_EVERY <= eng.t < self._next_swath):
                            self._update_swaths()           # (also when a rollback took the clock back)
                        # radar fields are refreshed at most every ~10 model seconds
                        PROF.lap("sim/storm swaths")
                        due = self._radar_due()
                        # also: right after a tornado zoom is placed, and while one runs every FRAME_WALL_ZOOM s of
                        # real time (a 10 m or 1 m zoom takes hours of real time for a 60 s frame interval)
                        # -- but never more than FRAME_SHARE of the run's time: each one rebuilds every grid's radar
                        # fields, and a ~10 m zoom's 82 s steps each got one (twice the run's time)
                        need_frame = (eng.t >= next_frame or getattr(self, "_frame_now", False)
                                      or (eng.tornado is not None
                                          and time.time() - getattr(self, "_frame_wall", 0.0)
                                          >= max(FRAME_WALL_ZOOM, getattr(self, "_frame_cost", 0.0) / FRAME_SHARE)))
                        tf0 = time.perf_counter()
                        if (due or need_frame) and eng.patches:
                            if (eng.t - fields_time >= self._fields_every or need_frame
                                    or set(fields_cache) != live):
                                self.env.radar_xy = [(r.x, r.y) for r in self.radars]     # fine lines: close in only
                                self.env.radar_clean = any(r.kind == "dow" for r in self.radars)   # DOWs: no debris
                                # the storms' echo as the model makes it: no hook joining or edge sharpening
                                self._checkpoint()
                                fields_cache = rd.build_fields(eng.patches, self.env, self.tornadoes,
                                                               nests=eng.nest_patches(),
                                                               holes=eng.nests.holes() if eng.nests else ())
                                fields_time = eng.t
                                PROF.lap("sim/radar fields (every grid's 3-D reflectivity, dual-pol, ...)")
                                if timing:
                                    log.warning("timing: radar fields %.2f s", time.perf_counter() - tw0)
                                    tw0 = time.perf_counter()
                                self._checkpoint()
                                self.vol_fields = (fields_cache, eng.t)      # the page's 3-D view (volume.py)
                                self._record_tornadoes(eng.t)
                                if not self._hurricane().get("on"):      # no SVR / TOR polygons on a hurricane
                                    PROF.lap("sim/tornado records and 3-D view history")
                                    self.warnings.step(fields_cache, eng.t)
                                    PROF.lap("sim/warnings")
                                    try:
                                        self._auto_zoom_step()
                                    except Exception as exc:     # never stop the run over it
                                        eng.note("nest", f"auto tornado zoom skipped: {exc}")
                                    PROF.lap("sim/auto tornado zoom")
                                    try:
                                        self._pace_storms()
                                    except Exception as exc:     # never stop the run over it
                                        eng.note("speed", f"storm pacing skipped a look: {exc}")
                        self._checkpoint()
                        PROF.lap("sim/storm pacing and the rest of the radar-fields look")
                        try:
                            self.metars.step(fields_cache, eng.t)
                        except Exception as exc:           # an observation must never stop the run
                            if not getattr(self, "_metar_failed", False):
                                self._metar_failed = True
                                log.exception("METARs failed")
                                eng.note("error", f"METARs: {exc}")
                        PROF.lap("sim/METARs")
                        if due:
                            self._radar_step(list(fields_cache.values()))
                            PROF.lap("sim/radar volumes (sweeps, Level II)")
                        if need_frame:
                            if timing:
                                tw1 = time.perf_counter()
                            self._checkpoint()
                            self._make_frame(fields_cache)
                            self._frame_cost = time.perf_counter() - tf0      # with the radar fields it rebuilt
                            self._checkpoint()
                            self._vol_history(fields_cache, eng.t)
                            if timing:
                                log.warning("timing: frame %.2f s (since the step: %.2f s)",
                                            time.perf_counter() - tw1, time.perf_counter() - tw0)
                            next_frame = eng.t + float(self.settings.get("frame_interval", 60.0))
                            PROF.lap("sim/map frames")
                        if self.chase_rec.on():
                            self._checkpoint()
                            try:
                                self.chase_rec.step()
                            except Exception as exc:     # never stop the run over it
                                eng.note("error", f"chase recording: {exc}")
                            PROF.lap("sim/chase replay recording")
                    except _RunStopped:
                        raise
                    except Exception as exc:
                        if not _out_of_memory(exc):
                            raise
                        # the card is full (nests, the tornado zoom, a radar's fields on top of the patches):
                        # give memory back and go on with less instead of the run ending
                        fields_cache, fields_time = {}, -1.0e9
                        self.vol_fields = None
                        oom_times = [t for t in oom_times if time.time() - t < 120.0] + [time.time()]
                        if len(oom_times) > 4:
                            raise RuntimeError(f"the GPU keeps running out of memory ({exc}): use a coarser grid, "
                                               "smaller patches or fewer nests") from exc
                        what = eng.recover_memory(stepping)
                        log.warning("out of GPU memory (%s): %s", exc, what)
                        eng.note("memory", f"the GPU ran out of memory: {what}; the run goes on")
                        next_frame = min(next_frame, eng.t)
                # The governor already reserves chase time. Give uncapped nested runs
                # the same opportunity to render, outside the model lock.
                if self.gov is None and self.host_page_on() and eng.nest_patches():
                    share = float((self.settings.get("host_page") or {}).get("share", 0.85))
                    share = min(1., max(.6, share))
                    self._stop.wait(min(.05, (time.perf_counter()-step_started)*(1/share-1)))
                # Level II encoding (CPU threads) behind fast volumes (30 s, several radars, a quick
                # run): wait for it rather than pile up volumes in memory (~80 MB of sweeps each).
                # Outside the lock, which the writers take when they finish
                PROF.lap("sim/after the step (memory recovery, ...)")
                while self._l2_pending > max(4, 2 * len(self.radars)) and not self._stop.is_set():
                    time.sleep(0.02)
                PROF.lap("sim/waiting for Level II encoding")
                # speed limit / measurement (supports live capping at any speed without cumulative debt)
                now_p = time.perf_counter()
                lim = max(0.0, float(self.settings.get("speed_limit", 0.0) or 0.0))
                if getattr(self, "_lim_reset", False) or lim != getattr(self, "_last_lim", 0.0):
                    self._lim_reset = False
                    if self.ra_on() and lim > 0:
                        hold = self.display_t()      # (the run-ahead buffer kept: what is shown goes on from here)
                        self._last_lim = lim
                        self.wall_start = now_p
                        self._model0 = hold
                    else:
                        self._last_lim = lim
                        self.wall_start = now_p - (eng.dt / lim if lim > 0 else 0.0)
                        self._model0 = eng.t - (eng.dt if lim > 0 else 0.0)
                    if hasattr(self, "_pace_hist") and len(self._pace_hist) > 1:
                        self._pace_hist = collections.deque([self._pace_hist[-1]])
                ra = self.ra_on()
                if getattr(self, "_ra_was", False) and not ra:
                    # (chase mode closed: what is shown jumps to the model, instead of the model waiting out the lead)
                    self.wall_start = now_p
                    self._model0 = eng.t
                self._ra_was = ra
                if ra and lim > 0:
                    shown = self.display_t()
                    nominal = self._model0 + (now_p - self.wall_start) * lim
                    if eng.t >= nominal and nominal - shown > 0.5:
                        self._model0, self.wall_start = shown, now_p     # (caught up: paced from what is shown)
                wall = now_p - self.wall_start
                model = eng.t - self._model0
                self.speed = model / wall if wall > 0 else 0.0
                lead = self.ra_lead(lim)
                if lim > 0:
                    # (with the run-ahead buffer, it waits only once the model is ``lead`` ahead of the display clock)
                    target_wall = (model - lead) / lim
                    if target_wall > wall:
                        end_t = self.wall_start + target_wall
                        while not self._stop.is_set() and not self._pause.is_set():
                            cur_lim = max(0.0, float(self.settings.get("speed_limit", 0.0) or 0.0))
                            if cur_lim != lim:
                                self._lim_reset = True
                                break
                            rem = end_t - time.perf_counter()
                            if rem <= 0:
                                break
                            ts_ = time.perf_counter()
                            self._stop.wait(min(rem, 0.04))
                            if self.gov is not None:
                                self.gov.on_sleep(time.perf_counter() - ts_)
                        self.rt_lag = 0.0
                    elif lead > 0.0 and model / lim >= wall:
                        self.rt_lag = 0.0                # (in the buffer: ahead of what is shown, by less than the lead)
                    elif self._realtime_on() and lim <= 1.0 + 1e-6:
                        # real-time chase: behind the wall clock -- no sleeps until it is back (the run over 1x, if
                        # the card has it), up to RT_CATCHUP s of model time; more than that is let go
                        debt = wall - model / lim
                        if debt * lim > RT_CATCHUP:
                            self.wall_start += debt - RT_CATCHUP / lim
                        self.rt_lag = min(debt * lim, RT_CATCHUP)
                    else:
                        self.wall_start = now_p
                        self._model0 = eng.t
                        self.rt_lag = 0.0
                else:
                    self.rt_lag = 0.0
                PROF.lap("sim/pacing sleep (the speed cap)")
                self._pace(eng.t)
                if self.gov is not None:
                    try:
                        self.gov.tick()
                    except Exception as exc:          # never stop the run over it
                        eng.note("speed", f"speed target skipped a look: {exc}")
                PROF.lap("sim/speed target")
                if PROF.due():
                    try:
                        self.last_profile = PROF.finish(self)
                    except Exception as exc:          # noqa: BLE001 - never stop the run over it
                        PROF.on = False
                        eng.note("speed", f"profile not saved: {exc}")
            self.status = "stopped"
        except _RunStopped:
            self.status = "stopped"
        except Exception as exc:
            self.error = f"{exc}\n{traceback.format_exc()}"
            if type(exc).__name__ in ("MissingTableAssets", "TableAssetError"):
                # gpuwm names its own `gpuwm fetch-tables`, which (run outside the viewer) stages
                # into the user profile, not runtime\tables where the viewer reads them
                how = (self._get_tables() if sys.platform == "darwin" else "run Setup.cmd again (TEMPO: "
                       "\"Setup.cmd tempo\" from a command prompt in the folder)")
                self.error = ("This microphysics needs lookup tables that are not installed: "
                              f"{how}, then start the run again.\n{self.error}")
            log.exception("simulation failed")
            faulted = gpu_fault(exc)
            if faulted:
                # the CUDA context is gone for good: every later GPU call in this process
                # fails the same way, so the server restarts (see __main__.supervise)
                restart_after_gpu_fault(self, exc)
            self.status = "error"
        self.syn_progress = None
        self._frames_done()
        try:
            self.chase_rec.finish()             # the last chase replay snapshot on disk
        except Exception:
            pass
        self._autosave(wait=True)
        try:                                    # the tornado list and damage survey (survey.py) in its folder
            from .survey import Survey
            st = json.loads((self.run_dir / "state.json").read_text()) if (self.run_dir / "state.json").is_file() else {}
            if st.get("tornado_tracks"):
                Survey(st).write(self.run_dir / "survey")
        except Exception:
            log.exception("could not write the run's tornado list / damage survey")
        # a stopped or failed run cannot go on: give its GPU memory back now instead of when the
        # next run starts (frames, radar pictures and Level II files are on the host and stay)
        fields_cache = None
        if self.engine is not None and not faulted:
            try:
                self.engine.release_gpu()
                free_gpu()
            except Exception:
                log.exception("could not release the run's GPU memory")

    def _autosave(self, wait: bool = False) -> None:
        """The run's state (what the page's /api/state shows: tornado tracks, warnings, storm tracks, events,
        settings, map and radars) to state.json in its folder, so a crash, a power cut or a closed window loses
        at most AUTOSAVE_EVERY of it (the tornado list, Google Earth and loop tools read this file).  Taken under
        the lock, written in the background, replaced in one step (never half a file)."""
        if self.engine is None:
            return
        try:
            with self.lock:
                d = self.info()
        except Exception:
            log.exception("autosave: could not read the run's state")
            return

        def write():
            try:
                self.run_dir.mkdir(parents=True, exist_ok=True)
                tmp = self.run_dir / ".state.json.part"
                tmp.write_text(json.dumps(d, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
                os.replace(tmp, self.run_dir / "state.json")
            except Exception:
                log.exception("autosave: could not write state.json")

        # An older asynchronous save must never overwrite the final stopped state.
        if self._save_thread is not None and self._save_thread.is_alive():
            if not wait:
                return
            self._save_thread.join()
        if wait:
            write()
        else:
            self._save_thread = threading.Thread(target=write, name="autosave", daemon=True)
            self._save_thread.start()

    # ------------------------------------------------------------ winter mode and fires (winter.py, fire.py)
    def _winter_cfg(self, hc: dict) -> dict:
        c = {**DEFAULT_SETTINGS["winter"], **(self.settings.get("winter") or {})}
        if c.get("on") and (hc.get("on") or self._syn_cfg().get("on")):
            self.notes.append("winter mode is not used in hurricane or synoptic runs")
            c["on"] = False
        return c

    def _wild_step(self) -> None:
        """The fires' and the snow's part between model steps: a failure stops that one, never the run."""
        for name in ("winter", "fire"):
            m = getattr(self, name)
            if m is None:
                continue
            try:
                m.step()
            except Exception as exc:                     # noqa: BLE001
                log.exception("%s mode stopped", name)
                setattr(self, name, None)
                self.engine.note("physics", f"{name} mode stopped: {exc}")

    def _ignite(self, kw: dict) -> None:
        """Light a fire at x, y (ground m) now."""
        if self.fire is None:
            from .fire import RunFire
            self.fire = RunFire(self, {**DEFAULT_SETTINGS["fire"], **(self.settings.get("fire") or {}),
                                       "on": True, "ignitions": []})
        self.fire.ignite(float(kw["x"]), float(kw["y"]), self.engine.t, str(kw.get("why") or ""))

    def wild(self, x: float, y: float, since: int = -1, t: float | None = None) -> dict:
        """Chase mode's and the map's snow at a ground point and fires, at or before model time t (server /api/c/wild).
        Caller holds the lock."""
        out = {"t": self.engine.t if t is None else t}
        if self.winter is not None:
            out["winter"] = self.winter.at(x, y, t)
        if self.fire is not None and self.fire.fire is not None:
            out["fire"] = self.fire.to_json(since, at=t)
        return out

    # ------------------------------------------------------------ hurricanes
    def _hurricane(self) -> dict:
        return {**DEFAULT_SETTINGS["hurricane"], **(self.settings.get("hurricane") or {})}

    def _build_ocean(self, hc: dict) -> None:
        """Hurricane mode: the sea under the run (hurricane.Ocean): the procedural SST map, water wherever
        Natural Earth has no land, and the reference column's sea at the SST under the first surface low (else
        the map centre)."""
        from . import hurricane as hur
        env = self.env
        sst = hur.ProceduralSST(int(hc.get("sst_seed") or 1), float(hc.get("sst_offset") or 0.0))
        land_fn = hur.land_mask()                 # Natural Earth land (the land cover stops at 20 N)
        cs = self.settings.get("cyclones") or []
        x, y = (float(cs[0]["x"]), float(cs[0]["y"])) if cs else (0.0, 0.0)
        lat, lon = self.proj.inv(x, y)
        ref = float(sst.celsius(lat, lon))
        env.ocean = hur.Ocean(env, sst, env.latlon, land_fn, wake=bool(hc.get("wake", True)),
                              mld=float(hc.get("mld") or 50.0), ref_sst_c=ref)
        env.ocean.ambient = min(max(float(hc.get("ambient", 0.3) or 0.0), 0.0), 1.0)
        self.engine.note("cyclone", f"hurricane mode: procedural SST map (seed {sst.seed}, offset {sst.offset:+.1f} C; "
                                    f"{ref:.1f} C under {'the first surface low' if cs else 'the map centre'}), "
                                    "sea-state drag, evaporation and sensible heat over water"
                                    + (f", a {env.ocean.mld:.0f} m mixed layer's cold wake" if env.ocean.wake else "")
                                    + f"; f-plane at {env.physics.latitude:.1f} deg")

    def _add_cyclone(self, kw: dict) -> None:
        """A surface low: a balanced warm-core seed vortex (hurricane.apply_vortex) of vmax_kt at rmw_km, its
        circulation r0_km across, then tracked (_cyclones_step)."""
        eng, env = self.engine, self.env
        if getattr(env, "ocean", None) is None:
            raise ValueError("surface lows need hurricane mode (Tropics tab), set before the run starts")
        x, y = float(kw["x"]), float(kw["y"])
        vmax = min(max(float(kw.get("vmax_kt", 30.0)), 10.0), 120.0) * KT
        rmw = min(max(float(kw.get("rmw_km", 90.0)), 15.0), 250.0) * 1000.0
        r0 = min(max(float(kw.get("r0_km", 500.0)), 2.0 * rmw / 1000.0), 1400.0) * 1000.0
        if eng.fixed:              # the circulation must fit the domain: its edges hold the plain environment
            half = 0.5 * min(eng.fixed, eng.fixed_ny) * env.grid.dx
            if r0 > 1.1 * half:
                eng.note("cyclone", f"surface low's circulation cut from {r0 / 1000:.0f} to {1.1 * half / 1000:.0f} km "
                                    "to fit the domain (Tropics tab: a bigger domain keeps a large low whole)")
                r0 = max(1.1 * half, 2.0 * rmw)
        vx, vy = self._motion("mean")
        s = StormStart(x=x, y=y, t0=eng.t, kind="vortex", radius=r0, strength=vmax, duration=0.0, vx=vx, vy=vy,
                       why="surface low", rmw=rmw)
        if eng.add_start(s) is None:
            return
        cid = 1 + max([c["id"] for c in self.cyclones], default=0)
        self.cyclones.append({"id": cid, "x": x, "y": y, "vx": vx, "vy": vy, "t": eng.t, "t0": eng.t, "rmw": rmw,
                              "pmin": None, "vmax": vmax, "track": [], "active": True, "cat": "TD",
                              "next_push": eng.t + 120.0, "pushes": 0, "seed_rmw": rmw})
        eng.hold_point = (x, y, 2.5 * rmw)
        if env.f == 0.0:
            eng.note("cyclone", "no Coriolis: the surface low spins down instead of organising (Physics tab)")

    def _cyclones_step(self) -> None:
        """Every CYCLONE_EVERY s: each surface low's centre (lowest smoothed surface pressure near where its
        motion puts it), lowest pressure, maximum 1-min wind and category; the domain kept on the strongest;
        and, until it reaches push_until_kt, an updraft push near its core every push_every_min."""
        eng = self.engine
        if not self.cyclones or getattr(self.env, "ocean", None) is None or eng.t < self._next_cyclone:
            return
        self._next_cyclone = eng.t + CYCLONE_EVERY
        from . import hurricane as hur
        hc = self._hurricane()
        lead = None
        for c in self.cyclones:
            if not c["active"] or eng.t <= c["t0"]:
                continue
            dt_ = eng.t - c["t"]
            px, py = c["x"] + c["vx"] * dt_, c["y"] + c["vy"] * dt_
            fix = hur.cyclone_fix(self.env, eng.patches, px, py, search=100000.0, ocean=self.env.ocean)
            if fix is None:
                c["active"] = False
                eng.note("cyclone", f"cyclone {c['id']} left the domain")
                continue
            tr = c["track"]
            tr.append([eng.t, fix["x"], fix["y"], round(fix["pmin"], 1), round(fix["vmax"] / KT, 1)])
            # its motion: least squares over the last hour of fixes (the centre jitters from fix to fix)
            recent = [q for q in tr if q[0] >= eng.t - 3600.0]
            if len(recent) >= 6:
                a = np.asarray(recent)
                tt = a[:, 0] - a[:, 0].mean()
                den = float((tt * tt).sum())
                if den > 0:
                    c["vx"] = float((tt * (a[:, 1] - a[:, 1].mean())).sum()) / den
                    c["vy"] = float((tt * (a[:, 2] - a[:, 2].mean())).sum()) / den
            c.update(x=fix["x"], y=fix["y"], t=eng.t, pmin=fix["pmin"], vmax=fix["vmax"], rmw=fix["rmw"])
            code, name = hur.category(fix["vmax"] / KT)
            order = ("TD", "TS", "C1", "C2", "C3", "C4", "C5")
            # down a category only once the wind is 4 kt below its threshold
            if (order.index(code) < order.index(c["cat"])
                    and order.index(hur.category(fix["vmax"] / KT + 4.0)[0]) >= order.index(c["cat"])):
                code = c["cat"]
            # a new category is announced once it has held for two fixes (no flapping at a threshold)
            c["cat_new"] = code if code != c["cat"] else None
            c["cat_held"] = c.get("cat_held", 0) + 1 if c["cat_new"] == c.get("cat_was_new") and c["cat_new"] else 0
            c["cat_was_new"] = c["cat_new"]
            if c["cat_new"] and c["cat_held"] >= 1:
                was = c["cat"]
                c["cat"] = code
                c["cat_held"] = 0
                eng.note("cyclone", f"cyclone {c['id']} is now a {name.lower()} ({was} -> {code}): "
                                    f"{fix['vmax'] / KT:.0f} kt, {fix['pmin']:.0f} hPa")
            if (hc.get("core_pushes") and fix["vmax"] / KT < float(hc.get("push_until_kt") or 64.0)
                    and eng.t >= c["next_push"]):
                self._core_push(c)
                c["next_push"] = eng.t + 60.0 * max(2.0, float(hc.get("push_every_min") or 10.0))
            if lead is None or fix["vmax"] > lead["vmax"]:
                lead = c
        if lead is not None:
            eng.hold_point = (lead["x"], lead["y"], 150000.0)
        self._cyclone_nests_step()

    def _cyclone_nests_step(self) -> None:
        """The hurricane nests asked for (hurricane nest_dx, nest_km): built once a cyclone has a fix, then each
        cyclone's box onto its newest fix."""
        eng = self.engine
        hc = self._hurricane()
        want = float(hc.get("nest_dx") or 0.0)
        if want <= 0.0:
            return
        if eng.cyc_nests is None:
            if self._cyc_nest_failed or not any(c["active"] and c["track"] for c in self.cyclones):
                return
            try:
                eng.cyclone_nests(want, float(hc.get("nest_km") or 250.0))
            except ValueError as exc:
                self._cyc_nest_failed = True
                eng.note("nest", f"hurricane nests not placed: {exc}")
                return
        eng.cyc_nests.follow(self.cyclones)

    def _cyclone_nests_set(self, kw: dict) -> None:
        """The page changed the hurricane nests during the run: off (dx 0), or about dx m with a km box."""
        if not self._hurricane().get("on"):
            raise ValueError("hurricane nests are for hurricane runs (Tropics tab)")
        dx = max(0.0, float(kw.get("dx") or 0.0))
        km = float(kw.get("km") or 250.0)
        h = dict(self.settings.get("hurricane") or {})
        h.update(nest_dx=dx, nest_km=km)
        self.settings["hurricane"] = h
        self._cyc_nest_failed = False
        eng = self.engine
        if dx <= 0.0:
            eng.cyclone_nests(0.0, km)
            return
        if not any(c["active"] and c["track"] for c in self.cyclones):
            eng.cyclone_nests(0.0, km)
            eng.note("nest", "hurricane nests asked for: they go on once a cyclone has been fixed")
            return
        eng.cyclone_nests(dx, km)
        eng.cyc_nests.follow(self.cyclones)

    def _core_push(self, c: dict) -> None:
        """An updraft push in the cyclone (genesis sooner): 6-9 m/s for 15 min, 6-9 km wide, moving with it, on a
        ring tied to the SEED low's radius of maximum wind -- 0.5-2 of it, and one push in four out in a rainband
        at 2-4 of it (at most 350 km).  Pushes placed by the measured radius of maximum wind followed its
        jumps while the storm formed down to the 20 km floor, and forced a pinhole core (R34 46 km for a
        Category 2, 2026-10-30)."""
        r = self._rng
        rmw = float(c.get("seed_rmw") or 75000.0)
        f = r.uniform(2.0, 4.0) if r.random() < 0.25 else r.uniform(0.5, 2.0)
        rr, th = min(rmw * f, 350000.0), r.uniform(0.0, 2.0 * math.pi)
        s = StormStart(x=c["x"] + rr * math.cos(th), y=c["y"] + rr * math.sin(th), t0=self.engine.t, kind="nudge",
                       radius=r.uniform(6000.0, 9000.0), strength=r.uniform(6.0, 9.0), zc=r.uniform(1200.0, 1800.0),
                       depth=r.uniform(1200.0, 1600.0), duration=900.0, ramp=300.0, vx=c["vx"], vy=c["vy"],
                       why="core push")
        if self.engine.add_start(s) is not None:
            c["pushes"] += 1

    def _cyclone_json(self, c: dict) -> dict:
        from .hurricane import category
        kt = (c["vmax"] or 0.0) / KT
        code, name = category(kt)
        return {"id": c["id"], "x": c["x"], "y": c["y"], "active": c["active"], "pmin": c["pmin"],
                "vmax_kt": round(kt, 1), "vmax_mph": round(kt * 1.15078, 0), "cat": code, "name": name,
                "rmw_km": round((c.get("rmw") or 0.0) / 1000.0, 1), "pushes": c.get("pushes", 0),
                "motion": [c["vx"], c["vy"]], "track": c["track"][-1500:]}

    # ------------------------------------------------------------ automatic storms
    def _auto(self) -> dict:
        return self.settings.get("auto_storms") or {}

    def _shape(self, axis: float | None = None, noise=(0.5, 1.0)) -> dict:
        """A random ragged shape for a nudge (StormStart aspect .. seed): stretched up to 2.2 : 1 (along ``axis``,
        rad, +-25 deg, when given), a lumpy outline, a lean downshear (0-3 km shear) of 0.05-0.3, 3-D noise.
        With CLASSIC_STARTS: none (a round push, the old nudging)."""
        if CLASSIC_STARTS:
            return {"aspect": 0.0}
        r = self._rng
        z = np.asarray(self.env.z_h)
        k3 = min(int(np.searchsorted(z, 3000.0)), len(z) - 1)
        sx = float(self.env.u_ground[k3] - self.env.u_ground[0])
        sy = float(self.env.v_ground[k3] - self.env.v_ground[0])
        sm = max(math.hypot(sx, sy), 1e-6)
        lean = r.uniform(0.05, 0.3) * min(sm / 15.0, 1.0)
        ang = (axis + r.uniform(-0.45, 0.45)) if axis is not None else r.uniform(0.0, math.pi)
        return {"aspect": r.uniform(1.0, 2.2), "angle": ang, "lobes": r.uniform(0.15, 0.45),
                "lobe_phase": r.uniform(0.0, 2.0 * math.pi), "tilt_x": lean * sx / sm, "tilt_y": lean * sy / sm,
                "noise": r.uniform(*noise), "seed": r.randrange(1, 2 ** 23), "tau": NUDGE_TAU}

    def _thermal_cluster(self, x: float, y: float, rh: float, wt: float, ramp: float, dur: float, vx: float,
                         vy: float, why: str, t0: float | None = None, axis: float | None = None):
        """A storm start the way the air does it: a weak, ragged mesoscale lift over the start (LIFT_W of the
        strength, the whole radius ``rh``, ``ramp`` / ``dur``) and on it CLUSTER_N thermals per 10 km of radius,
        each 1.6-3.2 km across (or THERMAL_MIN_DX cells), THERMAL_W of the strength, rooted in the boundary layer
        (0.7-1.3 km), with a random ragged shape, going up one after another over the first ~25 min for 4-10 min
        each.  Most die; the model picks the ones that grow and merges them into the storm.  On grids coarser than
        CLUSTER_DX: one softened, ragged push.  Returns the lift (the storm's start for mergers and the map)."""
        eng, r = self.engine, self._rng
        now = eng.t if t0 is None else t0
        dx = self.env.grid.dx
        if CLASSIC_STARTS:                          # 1.6's main push
            return eng.add_start(StormStart(x=float(x), y=float(y), t0=now, kind="nudge", radius=rh, strength=wt,
                                            zc=r.uniform(1200, 1900), depth=r.uniform(1200, 1700), duration=dur,
                                            ramp=ramp, vx=vx, vy=vy, why=why, aspect=0.0))
        if dx > CLUSTER_DX:
            return eng.add_start(StormStart(x=float(x), y=float(y), t0=now, kind="nudge", radius=rh, strength=wt,
                                            zc=r.uniform(1000, 1500), depth=r.uniform(1000, 1400), duration=dur,
                                            ramp=ramp, vx=vx, vy=vy, why=why,
                                            **dict(self._shape(axis, noise=(0.3, 0.6)), tau=10.0)))
        lift = eng.add_start(StormStart(x=float(x), y=float(y), t0=now, kind="nudge", radius=rh, strength=LIFT_W * wt,
                                        zc=r.uniform(800, 1100), depth=r.uniform(700, 900), duration=dur,
                                        ramp=ramp, vx=vx, vy=vy, why=why, **dict(self._shape(axis), tau=LIFT_TAU)))
        if lift is None:
            return None
        if CORE_W > 0:
            core = StormStart(x=float(x), y=float(y), t0=now, kind="nudge", radius=CORE_R * rh,
                              strength=CORE_W * wt, zc=r.uniform(1000, 1500), depth=r.uniform(1000, 1400),
                              duration=dur, ramp=ramp, vx=vx, vy=vy, why="thermal", tau=NUDGE_TAU, aspect=1.0)
            core.id = eng._next_start_id
            eng._next_start_id += 1
            eng.starts.append(core)
        n = int(round(r.uniform(*CLUSTER_N) * rh / 10000.0))
        n = min(max(n, 4), 24)
        area = 0.8 * rh
        span = min(ramp + 0.6 * dur, 1500.0)
        for k in range(n):
            # the first two go up at once near the middle, the rest anywhere on the lift through its first ~25 min
            tk = now + (r.uniform(0.0, 120.0) if k < 2 else r.uniform(60.0, span))
            rr = math.sqrt(r.random()) * area * (0.4 if k < 2 else 1.0)
            th = r.uniform(0.0, 2.0 * math.pi)
            px = x + vx * (tk - now) + rr * math.cos(th)
            py = y + vy * (tk - now) + rr * math.sin(th)
            tr = max(r.uniform(*THERMAL_R), THERMAL_MIN_DX * dx)
            s0 = StormStart(x=float(px), y=float(py), t0=float(tk), kind="nudge", radius=tr,
                            strength=wt * r.uniform(*THERMAL_W), zc=r.uniform(700, 1300), depth=r.uniform(500, 900),
                            duration=r.uniform(240.0, 600.0), ramp=r.uniform(90, 240), vx=vx, vy=vy, why="thermal",
                            **dict(self._shape(), tau=THERMAL_TAU))
            s0.id = eng._next_start_id
            eng._next_start_id += 1
            eng.starts.append(s0)
            if not eng._ensure_covered(s0):         # (inside the lift's patch, so practically never)
                eng.starts.remove(s0)
        eng.note("start", f"storm start #{lift.id}: {n} thermals over {2 * area / 1000:.0f} km on a "
                          f"{LIFT_W * wt:.1f} m/s lift")
        return lift

    def _start_storm(self, x: float, y: float, why: str, strength: float = 10.0, axis: float | None = None,
                     motion=None, outbreak: bool = False):
        """A storm start at (x, y) now, each with its own character so no two grow alike: a main
        push of its own size (x0.6-1.4), strength (x0.8-1.25), height and timing, moving at about
        the Bunkers right-mover motion (+-20 %, +-15 deg).  In OutbreakLab mode it grows for 7-20 min
        and lasts 17-42 min, else 4-10 min and 10-20 min.  In OutbreakLab mode only: 0-5 smaller satellite towers that go
        up at different times and merge into it, scattered over an ellipse (round cluster .. line of
        towers; lined up along ``axis`` (rad) on a boundary), and 0-3 separate cells sent into it
        later on their own motion (_plan_mergers).  Returns the main start, or None if a fixed-size
        domain could not take it."""
        eng, r = self.engine, self._rng
        vx, vy = motion if motion is not None else self._motion("rm")
        jitter, ang = r.uniform(0.8, 1.2), math.radians(r.uniform(-15, 15))
        vx, vy = (jitter * (vx * math.cos(ang) - vy * math.sin(ang)),
                  jitter * (vx * math.sin(ang) + vy * math.cos(ang)))
        ao = self._auto()
        size, push = r.uniform(0.6, 1.4), r.uniform(0.8, 1.25)
        if outbreak:
            # synoptic initiation: a gentler, slower lift than OutbreakLab's (8 m/s at most) -- the trigger
            # only; whether a storm grows out of it is up to the simulated air
            rh = float(ao.get("radius_km", 12.0)) * 1000.0 * size
            wt = 0.8 * float(ao.get("push", 10.0)) * push
            ramp = r.uniform(600, 1200)
            dur = ramp + r.uniform(600, 1200)
        elif ao.get("on"):
            rh = float(ao.get("radius_km", 12.0)) * 1000.0 * size
            wt = float(ao.get("push", 10.0)) * push
            ramp = r.uniform(420, 1200)
            dur = ramp + r.uniform(600, 1300)
        else:
            rh, wt = 10000.0 * size, strength * push
            ramp = r.uniform(240, 600)
            dur = ramp + r.uniform(360, 600)
        wt, rh, dur = self._boosted(x, y, wt, rh, dur)       # strong shear: a stronger, wider, longer push
        main = self._thermal_cluster(x, y, rh, wt, ramp, dur, vx, vy, why, axis=axis)
        if main is None:
            return None
        # synoptic storms (outbreak): no merger cells or satellite towers -- those are OutbreakLab's forcing; storms
        # that grow out of the simulated weather meet and merge on their own
        extras = bool(ao.get("on")) and not outbreak         # (a front's or an initiation area's storms alone get neither)
        if ao.get("mergers", True) and extras:
            self._plan_mergers(main)
        if not ao.get("towers", True) or not extras or (self.env.grid.dx <= CLUSTER_DX and not CLASSIC_STARTS):
            return main                             # (a thermal cluster has its own towers)
        zc, dp = ((1200, 1600), (1100, 1400)) if CLASSIC_STARTS else ((1000, 1500), (1000, 1300))
        n = r.choices(range(6), weights=[0.08, 0.17, 0.25, 0.25, 0.15, 0.10])[0]
        a = axis + r.uniform(-0.4, 0.4) if axis is not None else r.uniform(0.0, math.pi)
        aspect = r.uniform(1.8, 4.0) if axis is not None else r.uniform(1.0, 3.5)
        ca, sa = math.cos(a), math.sin(a)
        for _ in range(n):
            rr, th = math.sqrt(r.random()) * 0.7 * rh, r.uniform(0.0, 2.0 * math.pi)
            u, w = rr * math.cos(th), rr * math.sin(th) / aspect
            eng.add_start(StormStart(
                x=float(x + u * ca - w * sa), y=float(y + u * sa + w * ca), t0=eng.t + r.uniform(0, 600),
                kind="nudge", radius=rh * r.uniform(0.25, 0.5), zc=r.uniform(*zc),
                depth=r.uniform(*dp), strength=wt * r.uniform(0.7, 1.1), duration=r.uniform(360, 960),
                ramp=r.uniform(90, 300), vx=vx, vy=vy, why="tower", **self._shape(noise=(0.3, 0.6))))
        return main

    def _plan_mergers(self, main: StormStart) -> None:
        """0-3 separate cells (weights 30/40/20/10 %) sent into a new storm 15-50 min into its life,
        as nudgers (interactions.py): each moves on its own motion (the 0-6 km mean wind turned
        toward the left mover, +-15 deg) and meets the storm's updraft 12-25 min later, passing
        up to ~14 km ahead of or behind it -- under 10 km they usually merge, wider ones bridge or
        stay apart (Hastings & Richardson 2016), so each storm's later life goes its own way."""
        r = self._rng
        n = r.choices(range(4), weights=[0.3, 0.4, 0.2, 0.1])[0]
        mean, lm = np.asarray(self._motion("mean")), np.asarray(self._motion("lm"))
        for _ in range(n):
            mv = mean + r.uniform(0.0, 0.5) * (lm - mean)
            a = math.radians(r.uniform(-15, 15))
            mv = (float(mv[0] * math.cos(a) - mv[1] * math.sin(a)), float(mv[0] * math.sin(a) + mv[1] * math.cos(a)))
            self._mergers.append({"at": main.t0 + r.uniform(900, 3000), "main": main, "motion": mv,
                                  "lead": r.uniform(720, 1500), "aim": max(-14e3, min(14e3, r.gauss(0.0, 6000.0))),
                                  "strength": r.uniform(7.0, 11.0), "radius": r.uniform(4500, 8000)})
        self._mergers.sort(key=lambda m: m["at"])

    def _mergers_step(self) -> None:
        """Send the merger cells that are due at their storm's updraft; a storm without a deep
        updraft yet is tried again every 2 min for 16 min, then that cell is dropped."""
        eng = self.engine
        while self._mergers and eng.t >= self._mergers[0]["at"]:
            m = self._mergers.pop(0)
            m.setdefault("first", m["at"])
            try:
                eng.send_nudger(m["main"].position(eng.t), m["motion"], m["lead"], aim=m["aim"],
                                strength=m["strength"], radius=m["radius"])
            except ValueError as exc:
                if eng.t - m["first"] < 960.0:
                    m["at"] = eng.t + 120.0
                    self._mergers.append(m)
                    self._mergers.sort(key=lambda q: q["at"])
                else:
                    eng.note("nudger", f"merger cell for storm start #{m['main'].id} dropped: {exc}")
                break

    def _storm_near(self, x: float, y: float, r: float, echo: bool = True) -> bool:
        """A storm started within r (m) of (x, y) in the last 90 min, or (echo)
        precipitation below 9 km within r of it in a patch."""
        eng = self.engine
        if any(math.hypot(*np.subtract(s.position(eng.t), (x, y))) < r
               for s in eng.starts if s.t0 > eng.t - 5400.0 and s.why not in ("tower", "latch")):
            return True
        if not echo:
            return False
        dx = self.env.grid.dx
        k1 = max(int(np.searchsorted(self.env.z_h, 9000.0)), 1)
        n = r / dx
        for p in eng.patches:
            fi, fj = (x - p.world_x0()) / dx - 0.5, (y - p.world_y0()) / dx - 0.5
            i0, i1 = max(0, math.floor(fi - n)), min(p.rect.nx, math.ceil(fi + n) + 1)
            j0, j1 = max(0, math.floor(fj - n)), min(p.rect.ny, math.ceil(fj + n) + 1)
            if i0 >= i1 or j0 >= j1:
                continue
            # every scheme's precipitation (forcing.precipitation): P3 keeps all its ice in qi
            p3 = getattr(p.state, "qir", None) is not None
            for name in ("qr", "qs", "qg", "qh") + (("qi",) if p3 else ()):
                a = getattr(p.state, name, None)
                if a is not None and float(a[:k1, j0:j1, i0:i1].max()) > 3e-4:
                    return True
        return False

    def _warm_sector_step(self):
        """OutbreakLab mode: storms start at random in the open warm sector of the
        area -- not inside a front's air mass, not within 35 km of a storm."""
        ao, eng = self._auto(), self.engine
        if not ao.get("on") or not (float(ao.get("start_min", 15.0)) * 60.0 <= eng.t
                                    <= float(ao.get("end_min", 270.0)) * 60.0):
            return
        half = 500.0 * float(ao.get("area_km", 400.0))
        x0, y0, x1, y1 = _within((-half, -half, half, half), self._start_box())
        if x1 <= x0 or y1 <= y0:
            return
        lam = float(ao.get("rate", 1.2)) * (x1 - x0) / 1000.0 * (y1 - y0) / 1000.0 / 1e5 * eng.dt / 3600.0
        if self._rng.random() >= lam:
            return
        am = self.env.airmass
        for _ in range(12):
            x, y = self._rng.uniform(x0, x1), self._rng.uniform(y0, y1)
            if am and float(am.weight(np.array([x]), np.array([y]), eng.t)[0]) > 0.25:
                continue
            # mostly where the warm sector's texture is warmer and moister
            if self.texture is not None and self._rng.random() > 0.25 + 0.75 * float(
                    self.texture.favour(np.array([x]), np.array([y]), eng.t)[0]):
                continue
            if self._storm_near(x, y, 35000.0):
                continue
            if self._start_storm(x, y, "warm sector") is not None:
                eng.note("storm", f"storm fired in the warm sector at ({x / 1000:.0f}, {y / 1000:.0f}) km")
            break

    # ------------------------------------------------------------ synoptic mode
    def _syn_cfg(self) -> dict:
        raw = self.settings.get("synoptic") or {}
        cfg = {**syn.DEFAULTS, **raw}
        if raw and "area_v" not in raw:
            # settings from before storms could form anywhere carried the old 700 km box: anywhere now
            cfg["area_km"] = 0.0
        cfg["area_v"] = 2
        return cfg

    def _build_synoptic(self, start: dt.datetime) -> None:
        """The simulated weather for this run (the one the page previewed, if it did), and the run's base
        sounding from it: the column at the map centre at the start."""
        cfg = self._syn_cfg()
        seed = int(cfg.get("seed") or self.settings["seed"])
        cfg["seed"] = seed
        if cfg.get("source") == "sounding":
            # a chase day (chaseday.py): the run's own sounding as its warm sector, the dryline drawn in the Fronts tab
            # (if any) where the day starts
            cd = dict(cfg.get("chaseday") or {})
            cd["sounding"] = self.settings.get("sounding") or cd.get("sounding")
            dry = next((b for b in self.settings.get("boundaries") or [] if b.get("kind") == "dry"), None)
            cd["dryline"] = ({k: dry.get(k) for k in ("points", "heading", "side", "variation", "seed")}
                             if dry else None)
            cfg["chaseday"] = cd
        self.settings["synoptic"] = cfg          # the run's settings.json repeats this weather
        self.status = "building the weather"

        def progress(f, msg):
            self._checkpoint()
            self.syn_progress = (float(f), msg)

        try:
            self.synoptic = syn.world_for(self.proj, start, cfg, seed, progress=progress)
        except Exception:
            # Some weather readers wrap their progress callback exceptions.
            self._checkpoint()
            raise
        self._checkpoint()
        self.synoptic.keep_hourly = False
        self.syn_progress = None
        s = self.synoptic.sounding(0.0, 0.0, 0.0)
        if (self.settings.get("sounding") or {}).get("ice_cap", True):
            s = s.ice_capped()
        self.sounding = s
        self.diag = snd.diagnostics(s, south=self.south)

    def _synoptic_prepare(self) -> None:
        """Advance the weather ahead of the storms and work out what the next steps will read (fronts,
        initiation fields), outside the run's lock: a new 15-min time takes a second or two of CPU."""
        w, eng = self.synoptic, self.engine
        if w is None or eng is None:
            return
        self._checkpoint()
        w.advance_to(eng.t + syn.AHEAD)
        if eng.t >= self._syn_next_fronts - 60.0 or eng.t >= self._syn_next_ci - 60.0:
            w.diagnostics(max(eng.t, self._syn_next_ci))

    def _synoptic_step(self) -> None:
        w, eng = self.synoptic, self.engine
        if w is None:
            return
        if eng.t >= self._syn_next_fronts:
            self._syn_next_fronts = eng.t + SYN_FRONTS_EVERY
            an = w.analysis(eng.t)
            self.syn_boundaries = self._syn_fronts_as_boundaries(an, eng.t)
            if hasattr(w, "dl_boundary"):         # a chase day: discrete dryline storms move off it
                for b in self.syn_boundaries:
                    if b.kind == "dry":
                        b.latch = False
                try:
                    self._chaseday_ready(w, eng.t)
                except Exception as exc:          # (the sky only)
                    eng.note("synoptic", f"chase day cumulus readiness skipped: {exc}")
            self._syn_summary = w.summary(eng.t)
        if eng.t >= self._syn_next_ci:
            self._syn_next_ci = eng.t + SYN_CI_EVERY
            self._synoptic_feedback()
            self._synoptic_initiate()

    def _synoptic_feedback(self) -> None:
        """Two-way: the storm patches' lowest-level air and rain -- what their real microphysics made of it:
        cold pools, outflow, rain-cooled and moistened air -- block-averaged on the weather's 25 km grid and
        handed back to it (SynopticWorld.ingest_storms).  The weather then carries the outflow on, other patches'
        edges see it, later storms fire on its boundaries, and its own convection scheme stays off there."""
        from .forcing import precipitation
        eng, w, env = self.engine, self.synoptic, self.env
        if not eng.patches:
            return
        host = lambda a: a.get() if hasattr(a, "get") else np.asarray(a)
        dx = env.grid.dx
        b = max(1, int(round(syn.DX / dx)))
        z0 = float(env.z_h[0])
        k1 = max(int(np.searchsorted(env.z_h, 1000.0)), 1)
        thb0 = float(np.asarray(env.base.thb)[0])
        X, Y, TH, Q, R = [], [], [], [], []
        for p in eng.patches:
            st = p.state
            ny, nx = p.rect.ny // b * b, p.rect.nx // b * b
            if ny == 0 or nx == 0:
                continue

            def blocks(a):
                return host(a[:ny, :nx].reshape(ny // b, b, nx // b, b).mean(axis=(1, 3))).astype(np.float64)

            pr = precipitation(st, k1)
            # surface rain (mm/h): the lowest kilometre's precipitation at ~6 m/s fall speed
            rain = blocks(pr.mean(axis=0)) * 1.2 * 6.0 * 3600.0 if pr is not None else np.zeros((ny // b, nx // b))
            jj, ii = np.meshgrid(np.arange(ny // b), np.arange(nx // b), indexing="ij")
            X.append(p.world_x0() + (ii * b + 0.5 * b) * dx)
            Y.append(p.world_y0() + (jj * b + 0.5 * b) * dx)
            TH.append(blocks(st.thp[0]) + thb0)
            Q.append(blocks(st.qv[0]))
            R.append(rain)
        if X:
            cat = lambda L: np.concatenate([a.ravel() for a in L])
            w.ingest_storms(cat(X), cat(Y), cat(TH), cat(Q), cat(R), z0, eng.t)

    @staticmethod
    def _syn_fronts_as_boundaries(an: dict, t: float) -> list:
        """The simulated fronts and drylines as boundaries.Boundary (ground metres, air mass on the cold / dry
        side, moving the way the cold air pushes), for latching storms and firing squall lines."""
        kinds = {"cold": "cold", "warm": "warm", "stationary": "stationary", "dry": "dry"}
        out = []
        for k, fr in enumerate(an.get("fronts", [])):
            P = np.asarray(fr["points"], dtype=np.float64) * 1000.0
            if len(P) < 2:
                continue
            d = P[-1] - P[0]
            left = np.array([-d[1], d[0]]) / max(float(np.hypot(*d)), 1.0)
            warm = left * fr["side"]                     # toward the warm / moist air
            toward = warm if fr["kind"] in ("cold", "dry") else -warm
            b = Boundary.new(kinds[fr["kind"]], P.tolist(), side=-int(fr["side"]),
                             heading=float(math.degrees(math.atan2(toward[0], toward[1])) % 360.0),
                             init_rate=0.0, latch=True, diurnal=False)      # (the simulated weather's: storms ride them, as before)
            vx, vy = b.velocity()                        # stored as where it was at t = 0, like every boundary
            b.points = [[px - vx * t, py - vy * t] for px, py in b.points]
            b.id = 1000 + k
            b.seed = 1000 + k
            out.append(b)
        return out

    def _syn_why(self, x: float, y: float) -> tuple:
        """What lifts the air at (x, y): the nearest simulated boundary within 90 km on its warm side, or the
        open warm sector.  Returns (label, boundary or None)."""
        best = None
        for b in self.syn_boundaries:
            P = b.points_at(self.engine.t)
            d, over, _ = signed_distance(P, np.array([x]), np.array([y]))
            ahead = -float(d[0]) * b.side
            if over[0] <= 0 and -15000.0 <= ahead <= 90000.0 and (best is None or ahead < best[0]):
                best = (ahead, b)
        if best is None:
            return "warm sector", None
        names = {"cold": "cold front", "warm": "warm front", "stationary": "stationary front", "dry": "dryline"}
        return names.get(best[1].kind, best[1].kind), best[1]

    def _synoptic_initiate(self) -> None:
        """Storms form where the simulated air lets them: drawn every SYN_CI_EVERY s from the initiation-rate
        field (CAPE, CIN and lift from fronts, drylines, convergence and the trough's ascent) inside the
        storm area, at most max_storms at a time, each moving as the column it forms in says (Bunkers right
        mover); on a cold front whose shear runs along it, a squall line instead."""
        cfg, eng, w = self._syn_cfg(), self.engine, self.synoptic
        d = w.diagnostics(eng.t)
        rate = np.asarray(d["ci"], dtype=np.float64) * max(float(cfg.get("rate", 1.0)), 0.0)
        Xd, Yd = w.X[w.dsl], w.Y[w.dsl]
        from scipy.ndimage import maximum_filter
        cape = np.maximum(np.asarray(d["mlcape"], np.float64), np.asarray(d.get("mucape", 0.0), np.float64))
        self._syn_cape = (np.asarray(Xd, np.float64).ravel(), np.asarray(Yd, np.float64).ravel(),
                          maximum_filter(cape, size=3, mode="nearest"),     # storm_scale's inflow CAPE
                          np.asarray(d["shear6"], np.float64))               # start_boost's shear
        # anywhere the weather allows (area_km 0, the default), or a square of area_km around the map centre;
        # max_storms keeps the GPU's patches in check either way
        area = float(cfg.get("area_km") or 0.0)
        half = 500.0 * area if area > 0 else 1e12
        x0, y0, x1, y1 = _within((-half, -half, half, half), self._start_box())
        if x1 <= x0 or y1 <= y0:
            return
        rate = np.where((Xd >= x0) & (Xd <= x1) & (Yd >= y0) & (Yd <= y1), rate, 0.0)
        spacing = 1000.0 * max(float(cfg.get("spacing_km") or 45.0), 10.0)
        cell_km2 = (2.0 * syn.DX / 1000.0) ** 2
        lam = float(rate.sum()) * cell_km2 / 1e5 * SYN_CI_EVERY / 3600.0
        if lam <= 0.0:
            return
        n, p = 0, math.exp(-lam)                # Poisson draw (Knuth)
        acc = self._rng.random()
        while acc > p and n < 20:
            n += 1
            acc *= self._rng.random()
        live = sum(1 for s in eng.starts if (s.why.startswith("synoptic") or s.why.endswith(" line")) and s.t0 > eng.t - 5400.0)
        n = min(n, int(cfg.get("max_storms", 10)) - live)
        if n <= 0:
            return
        cum = np.cumsum(rate.ravel())
        for _ in range(n):
            for _try in range(12):
                c = int(np.searchsorted(cum, self._rng.random() * cum[-1]))
                c = min(c, cum.size - 1)
                x = float(Xd.ravel()[c] + self._rng.uniform(-syn.DX, syn.DX))
                y = float(Yd.ravel()[c] + self._rng.uniform(-syn.DX, syn.DX))
                # discrete storms keep their distance, as on a real dryline (~30-60 km apart)
                if not (x0 <= x <= x1 and y0 <= y <= y1) or self._storm_near(x, y, spacing * self._rng.uniform(0.8, 1.35)):
                    continue
                label, b = self._syn_why(x, y)
                if b is not None and b.kind == "cold" and self._rng.random() < self._line_chance(b, b.points_at(eng.t), eng.t):
                    if eng.t - self._line_last.get(b.id, -1e9) >= LINE_EVERY:
                        P = b.points_at(eng.t)
                        L = float(np.sum(np.hypot(*np.diff(P, axis=0).T)))
                        if self._fire_line(b, P, L, (x0, y0, x1, y1), None, spacing=SYN_LINE_SPACING):
                            self._line_last[b.id] = eng.t
                            break
                motion = w.storm_motion(x, y, eng.t)
                if self._start_storm(x, y, f"synoptic: {label}", motion=motion, outbreak=True) is not None:
                    eng.note("storm", f"a storm formed on the {label} at ({x / 1000:.0f}, {y / 1000:.0f}) km "
                                      f"(simulated weather)")
                break

    # ------------------------------------------------------------ zones
    def _start_box(self):
        """Where new storms may fire: the firing area the user dragged out (settings "fire_area", ground
        metres x0, y0, x1, y1), within a fixed-size domain's start area; None = anywhere.  Storms placed
        by hand and nudgers are not limited by it."""
        fa = self.settings.get("fire_area")
        box = None
        if fa and len(fa) == 4:
            box = (min(fa[0], fa[2]), min(fa[1], fa[3]), max(fa[0], fa[2]), max(fa[1], fa[3]))
        return _intersect(box, self.engine.start_area())

    def _zones_step(self):
        eng = self.engine
        area = self._start_box()
        for z in self.zones:
            if not (z.t_start <= eng.t <= z.t_end):
                continue
            zone = (min(z.x0, z.x1), min(z.y0, z.y1), max(z.x0, z.x1), max(z.y0, z.y1))
            x0, y0, x1, y1 = _within(zone, area)
            if x1 <= x0 or y1 <= y0:
                continue                        # wholly outside the fixed-size domain
            # the zone's rate is for all of it; a fixed-size domain gets its share
            share = (x1 - x0) * (y1 - y0) / max((zone[2] - zone[0]) * (zone[3] - zone[1]), 1.0)
            lam = z.rate * share * eng.dt / 3600.0
            if self._rng.random() >= lam:
                continue
            for _ in range(20):
                x = self._rng.uniform(x0, x1)
                y = self._rng.uniform(y0, y1)
                if not self._storm_near(x, y, z.spacing, echo=bool(self._auto().get("on"))):
                    self._start_storm(x, y, f"initiation area {z.id}", strength=z.strength)
                    break

    # ------------------------------------------------------------ radars
    def _cut_offsets(self, r: rd.Radar):
        offs, acc = [], 0.0
        for c in r.cuts:
            offs.append(acc)
            acc += c.seconds
        return offs

    def _radar_due(self) -> bool:
        t = self.engine.t
        for r in self.radars:
            if r.vol_start is None:
                r.vol_start = t
            if r.next_cut < len(r.cuts) and t >= r.vol_start + self._cut_offsets(r)[r.next_cut]:
                return True
        return False

    def _radar_step(self, fields):
        t = self.engine.t
        for r in self.radars:
            offs = self._cut_offsets(r)
            while r.next_cut < len(r.cuts) and t >= r.vol_start + offs[r.next_cut]:
                self._checkpoint()
                cut = r.cuts[r.next_cut]
                data = rd.sample_cut(r, cut, self.proj, fields,
                                     wind=(self.env.z_h, self.env.u_ground, self.env.v_ground),
                                     terrain=self.env.terrain)
                start_ms = self.start_ms + int(round((r.vol_start + offs[r.next_cut]) * 1000))
                if r.noise:      # the same sweep scatters the same way every time (map, polling, Level II)
                    rd.add_noise(r, cut, data, (zlib.crc32(r.icao.encode()) ^ start_ms) & 0x7FFFFFFF)
                # RadarPainter's clutter / clear-air layer, drifting with the 0-1 km wind
                rd.add_contamination(r, cut, data, (start_ms - self.start_ms) / 1000.0, self._low_wind(),
                                     when=level2.utc(start_ms),
                                     towns=self._radar_towns(r))
                rd.add_terrain_clutter(r, cut, data, (start_ms - self.start_ms) / 1000.0)    # the hills it meets
                rd.range_fold(r, cut, data)             # distant echoes overlaying a Doppler cut: RF
                enc = rd.encode(r, cut, data)
                r.vol_sweeps.append({"cut": cut, "nrad": cut.nrad, "start_ms": start_ms,
                                     "first_gate": rd.LEGACY_DOP_FIRST if r.kind == "legacy" else cut.first,
                                     "gate": cut.gate,
                                     "ref_first": rd.LEGACY_REF_FIRST if r.kind == "legacy" else cut.first,
                                     "ref_gate": cut.gate * (rd.LEGACY_REF_GATES if r.kind == "legacy" else 1),
                                     "dur_ms": cut.seconds * 1000.0, "az0": 0.0, "moments": enc,
                                     "nyquist": r.nyquist(cut)})
                # display: the lowest tilt of each kind
                if abs(cut.elev - r.cuts[0].elev) < 0.01:
                    self._store_display(r, cut, data, start_ms)
                    self._sample_tornadoes(r, cut, data)
                r.next_cut += 1
            if r.next_cut >= len(r.cuts):
                sweeps, vol_ms = r.vol_sweeps, self.start_ms + int(round(r.vol_start * 1000))
                r.vol_sweeps = []
                r.next_cut = 0
                r.vol_start += r.volume_seconds
                if r.export and sweeps:
                    self._l2_pending += 1
                    self._l2_pool.submit(self._write_volume, r.icao, r.lat, r.lon, r.elev_m, r.vcp,
                                         vol_ms, sweeps, r.kind == "legacy")
                r.volumes_written += 1

    def _radar_towns(self, r):
        """(n, 3): the towns within 70 km of radar r, km east and north of it and population (cached)."""
        cache = self.__dict__.setdefault("_rtowns", {})
        if r.icao not in cache:
            cs = geo.cities() or []
            lat = np.array([c["lat"] for c in cs], np.float64)
            lon = np.array([c["lon"] for c in cs], np.float64)
            pop = np.array([c["pop"] for c in cs], np.float64)
            ex = (lon - r.lon) * 111.32 * math.cos(math.radians(r.lat))
            ny = (lat - r.lat) * 110.57
            keep = np.hypot(ex, ny) < 70.0
            cache[r.icao] = np.stack([ex[keep], ny[keep], pop[keep]], axis=1) if keep.any() else np.zeros((0, 3))
        return cache[r.icao]

    def _low_wind(self):
        low = np.asarray(self.env.z_h) <= 1000.0
        return float(np.mean(self.env.u_ground[low])), float(np.mean(self.env.v_ground[low]))

    TRACK_EVERY = 20.0             # s between a tornado track's points

    def _record_tornadoes(self, t: float) -> None:
        """A point on each confirmed tornado's track: where it is, the model's peak wind and Vrot, the radar's
        latest Vrot and CC at it and the EF estimate (radar.ef_estimate).  From the model's own tornado
        tracker, so the radar's contamination and noise never move the track."""
        for c in self.tornadoes.items:
            if not c.found or c.seen < rd.TORNADO_CONFIRM:
                continue
            pts = self.tor_paths.setdefault(c.id, [])
            if pts and t - pts[-1][0] < self.TRACK_EVERY:
                continue
            resolved = c.wm is not None                 # its grid resolves it: the model's own peak wind
            wind = (c.wm if resolved else c.ve if c.ve is not None
                    else rd.DEBRIS_V0 + c.s * (rd.DEBRIS_V1 - rd.DEBRIS_V0))
            rad = self._tor_radar.get(c.id, {})
            fresh = t - rad.get("t", -1e9) < 300.0
            vr = rad.get("vrot") if fresh else None
            cc = rad.get("cc") if fresh else None
            ef = rd.ef_estimate(wind, vr if vr is not None else c.vrot, cc, resolved=resolved)
            w_m = float(getattr(c, "width", 0.0) or 0.0)
            if w_m <= 0.0:
                sc = min(max((float(wind) - rd.DEBRIS_V0) / (rd.DEBRIS_V1 - rd.DEBRIS_V0), 0.04), 1.0)
                w_m = 2.0 * (80.0 + 330.0 * (sc ** 1.15)) * min(max(float(wind) / rd.EF_WIND[0], 0.8), 2.1)
            pp = getattr(c, "pp", None)
            pts.append((t, float(c.x), float(c.y), round(float(wind), 1), round(float(c.vrot), 1),
                        None if vr is None else round(vr, 1), None if cc is None else round(cc, 2), ef, round(w_m, 1),
                        None if pp is None else round(float(pp), 1), 1 if resolved else 0))

    def _sample_tornadoes(self, r, cut, data) -> None:
        """The radar's view of each confirmed tornado on its lowest tilt: Vrot from the strongest inbound and
        outbound within 2.5 km (Doppler cuts), the lowest CC within 1.5 km where there is echo (> 20 dBZ)."""
        import cupy as cp
        tors = [c for c in self.tornadoes.items if c.found and c.seen >= rd.TORNADO_CONFIRM]
        if not tors:
            return
        nrad, ng = data["REF"].shape
        daz = 360.0 / nrad
        for c in tors:
            lat, lon = self.proj.inv(np.array([c.x]), np.array([c.y]))
            lat, lon = float(np.asarray(lat).ravel()[0]), float(np.asarray(lon).ravel()[0])
            ex = (lon - r.lon) * 111320.0 * math.cos(math.radians(r.lat))
            ny = (lat - r.lat) * 110570.0
            rng = math.hypot(ex, ny)
            if rng < 5000.0 or rng > 230000.0:
                continue
            az = math.degrees(math.atan2(ex, ny)) % 360.0
            g0 = int((rng - cut.first) / cut.gate)
            out = self._tor_radar.setdefault(c.id, {})
            for name, reach in (("VEL", 2500.0), ("RHO", 1500.0)):
                if name == "VEL" and cut.kind not in ("dop", "both"):
                    continue
                if name == "RHO" and cut.kind not in ("surv", "both"):
                    continue
                ng_m = min(ng, cut.n_dop if name == "VEL" else rd.DOP_NGATES)
                dg = int(reach / cut.gate) + 1
                da = int(math.degrees(reach / rng) / daz) + 1
                g_lo, g_hi = max(g0 - dg, 0), min(g0 + dg + 1, ng_m)
                if g_lo >= g_hi:
                    continue
                rays = [(int(az / daz) + k) % nrad for k in range(-da, da + 1)]
                has = cp.asnumpy(data["_has"][rays, g_lo:g_hi])
                vals = cp.asnumpy(data[name][rays, g_lo:g_hi])
                if name == "VEL":
                    v = vals[has]
                    if v.size >= 4:
                        out["vrot"] = float(0.5 * (np.percentile(v, 98) - np.percentile(v, 2)))
                else:
                    ref = cp.asnumpy(data["REF"][rays, g_lo:g_hi])
                    v = vals[has & (ref > 20.0)]
                    if v.size >= 4:
                        out["cc"] = float(np.percentile(v, 5))
            out["t"] = self.engine.t

    def tornado_tracks(self) -> list:
        """The run's tornado tracks for the map: each one's points smoothed (a 5-point running mean of the
        positions), with the EF estimate along it, its peak and whether it is on the ground now."""
        live = {c.id for c in self.tornadoes.items if c.found and c.seen >= rd.TORNADO_CONFIRM}
        out = []
        for tid, pts in self.tor_paths.items():
            if len(pts) < 2:
                continue
            xy = np.array([[p[1], p[2]] for p in pts], np.float64)
            k = min(2, (len(xy) - 1) // 2)
            if k > 0:
                pad = np.concatenate([np.repeat(xy[:1], k, 0), xy, np.repeat(xy[-1:], k, 0)])
                xy = np.mean([pad[i:i + len(xy)] for i in range(2 * k + 1)], axis=0)
                xy[0], xy[-1] = [pts[0][1], pts[0][2]], [pts[-1][1], pts[-1][2]]
            max_w_m = max((float(p[8]) for p in pts if len(p) > 8 and p[8]), default=0.0)
            if max_w_m <= 0.0:
                pk_w = max(float(p[3]) for p in pts)
                sc = min(max((pk_w - rd.DEBRIS_V0) / (rd.DEBRIS_V1 - rd.DEBRIS_V0), 0.04), 1.0)
                max_w_m = 2.0 * (80.0 + 330.0 * (sc ** 1.15)) * min(max(pk_w / rd.EF_WIND[0], 0.8), 2.1)
            w_yd = int(10 * round(max_w_m * 1.0936133 / 10.0)) if max_w_m * 1.0936133 >= 100 else int(5 * round(max_w_m * 1.0936133 / 5.0))
            out.append({"id": tid, "active": tid in live,
                        # t, x, y, EF, the model's peak wind (m/s), the Vrot rated on (m/s), CC, width (m), the
                        # lowest surface p' (hPa; chase mode's tornado graph), 1 when the grid resolves the tornado
                        "pts": [[round(p[0]), round(float(a), 1), round(float(b), 1), max(p[7], 0), round(float(p[3]), 1),
                                 round(float(p[5] if p[5] is not None else p[4]), 1), p[6],
                                 round(float(p[8]), 1) if len(p) > 8 else round(max_w_m, 1),
                                 p[9] if len(p) > 9 else None, p[10] if len(p) > 10 else 0]
                                for p, (a, b) in zip(pts, xy)],
                        "ef": max(max(p[7] for p in pts), 0), "wind": max(p[3] for p in pts),
                        "vrot": max((p[5] or p[4]) for p in pts),
                        "cc": min((p[6] for p in pts if p[6] is not None), default=None),
                        "width": round(max_w_m, 1), "width_yd": max(w_yd, 25),
                        "t0": pts[0][0], "t1": pts[-1][0]})
        return out

    def _store_display(self, r, cut, data, start_ms):
        import cupy as cp
        has = data["_has"] & (data["REF"] >= r.floor_dbz)
        if "_contam" in data:
            has = has | (data["_has"] & data["_contam"])
        ng = data["_ngate"]
        disp = r.latest
        meta = {"icao": r.icao, "lat": r.lat, "lon": r.lon, "x": r.x, "y": r.y, "elev": cut.elev,
                "nrad": cut.nrad, "first": cut.first, "gate": cut.gate, "t_ms": start_ms, "kind": r.kind,
                "conv": float(self.proj.convergence(r.lon))}
        if cut.kind in ("surv", "both"):
            ref, rh, rmeta = data["REF"], has, dict(meta, ngate=ng)
            if r.kind == "legacy":                        # a 1990s radar: 1 km reflectivity gates
                ref, rh = rd.legacy_ref(ref[:, :ng], has[:, :ng])
                rmeta = dict(meta, ngate=ref.shape[1], first=rd.LEGACY_REF_FIRST, gate=cut.gate * rd.LEGACY_REF_GATES)
            code = cp.where(rh, cp.clip(cp.rint(ref * 2 + 66), 2, 255), 0).astype(cp.uint8)
            disp["REF"] = (dict(rmeta, scale=2.0, offset=66.0), cp.asnumpy(code))
            for m in (("ZDR", "RHO") if r.dualpol else ()):
                sc, off, bits = rd.MOMENTS[m]
                nd = min(ng, rd.DOP_NGATES)
                c = cp.where(has[:, :nd], cp.clip(cp.rint(data[m][:, :nd] * sc + off), 2, 255), 0)
                disp[m] = (dict(meta, ngate=nd, scale=sc, offset=off), cp.asnumpy(c.astype(cp.uint8)))
        if cut.kind in ("dop", "both"):
            nd = min(ng, cut.n_dop)
            v = data["VEL"][:, :nd]
            if r.alias:                                   # as Level II carries it: folded at the Nyquist
                v = cp.mod(v + cut.nyquist, 2.0 * cut.nyquist) - cut.nyquist
            h = has[:, :nd]
            rf = data["_rf"][:, :nd] if "_rf" in data else cp.zeros(h.shape, dtype=bool)
            vsc = 2.0 if r.alias else rd.VEL_DEALIASED_SCALE      # dealiased: 1 m/s steps, past 142 mph
            code = cp.where(h, cp.clip(cp.rint(v * vsc + 129), 2, 255), 0)
            code = cp.where(rf, 1, code).astype(cp.uint8)             # range folded: purple
            disp["VEL"] = (dict(meta, ngate=nd, scale=vsc, offset=129.0), cp.asnumpy(code))
            # storm-relative: subtract the Bunkers right-mover along each radial (on the grid, as az is)
            um, vm = self.env.storm_motion
            az = cp.radians((cp.arange(cut.nrad) + 0.5) * 360.0 / cut.nrad - meta["conv"])
            vs = (um * cp.sin(az) + vm * cp.cos(az))[:, None] * math.cos(math.radians(cut.elev))
            srv = v - vs
            code = cp.where(rf, 1, cp.where(h, cp.clip(cp.rint(srv * vsc + 129), 2, 255), 0)).astype(cp.uint8)
            disp["SRV"] = (dict(meta, ngate=nd, scale=vsc, offset=129.0, motion=[um, vm]), cp.asnumpy(code))
            sw = data["SW"][:, :nd]
            code = cp.where(rf, 1, cp.where(h, cp.clip(cp.rint(sw * 2 + 129), 2, 255), 0)).astype(cp.uint8)
            disp["SW"] = (dict(meta, ngate=nd, scale=2.0, offset=129.0), cp.asnumpy(code))

    def _write_volume(self, icao, lat, lon, elev, vcp, vol_ms, sweeps, legacy=False):
        try:
            if legacy:                    # a 1990s WSR-88D: message type 1 radials, as archived then
                data = level2.encode_volume_legacy(icao, lat, lon, elev, vcp, vol_ms, sweeps)
            else:
                data = level2.encode_volume(icao, lat, lon, elev, vcp, vol_ms, sweeps)
            name = level2.archive_name(icao, vol_ms, legacy)
            d = self.run_dir / icao
            d.mkdir(parents=True, exist_ok=True)
            part = d / f".{name}.part"          # whole volumes only: polling lists names starting with the site
            part.write_bytes(data)
            os.replace(part, d / name)
            with self.lock:
                self.l2_index.setdefault(icao, []).append((name, len(data)))
            log.info("Level II %s (%d kB)", name, len(data) // 1024)
        except Exception:
            log.exception("Level II write failed")
        finally:
            with self.lock:
                self._l2_pending -= 1

    # ------------------------------------------------------------ frames
    def _vol_history(self, fields_cache, t):
        """The 3-D view's replay (volume.snapshot): the patches' volumes now, every volume.HISTORY_EVERY s of model
        time, written to run_dir/vol3d by a thread of its own (skipped while the last one is still being written)."""
        from . import volume
        if not self.settings.get("vol_history", True) or not fields_cache:
            return
        # past volume.HISTORY_MAX_MB on disk the snapshots thin out (twice the spacing, then four times, ...)
        every = volume.HISTORY_EVERY * 2 ** int(getattr(self, "_vol_hist_bytes", 0) / (volume.HISTORY_MAX_MB * 1e6))
        if t - getattr(self, "_vol_hist_t", -1.0e9) < every - 1.0:
            return
        th = getattr(self, "_vol_hist_thread", None)
        if th is not None and th.is_alive():
            return
        try:
            snap = volume.snapshot(fields_cache, {p.id: p for p in self.engine.patches + self.engine.nest_patches()})
        except Exception as exc:              # the replay must never stop the run (out of memory included)
            if not getattr(self, "_vol_hist_failed", False):
                self._vol_hist_failed = True
                log.warning("3-D replay snapshot failed: %s", exc)
            return
        self._vol_hist_t = t
        folder = self.run_dir / "vol3d"

        def write():
            try:
                self._vol_hist_bytes = getattr(self, "_vol_hist_bytes", 0) + volume.save_snapshot(folder, t, snap)
            except Exception as exc:
                log.warning("3-D replay snapshot not written: %s", exc)
        self._vol_hist_thread = threading.Thread(target=write, name="vol3d", daemon=True)
        self._vol_hist_thread.start()

    def _make_frame(self, fields_cache):
        eng = self.engine
        self._frame_now, self._frame_wall = False, time.time()
        per = {}
        metas = []
        made = {}                                   # patch id -> its products, for the nests' parents
        for p in eng.patches:
            self._checkpoint()
            prods = made[p.id] = products.patch_products(p, fields_cache.get(p.id))
            self._frame_owned(p, prods)
            meta = p.to_json()
            metas.append(meta)
            for name, arr in prods.items():
                per.setdefault(name, []).append((meta, arr))
        self._frame_nests(fields_cache, made, per)
        epoch = self.start_ms + int(round(eng.t * 1000))
        fr = Frame(t=eng.t, epoch_ms=epoch, patches=metas, products={}, nests=eng.nests.to_json() if eng.nests else [],
                   zooms=self._frame_zooms())
        # storm-track swaths live on world tiles, so they stay after a patch moves on (_update_swaths)
        blobs = {}
        try:
            blobs["owtrack"] = self.owswath.snapshot()       # (packed with the frame, _add_frame)
        except Exception as exc:
            self._swath_note("owtrack", exc)
        for name, store in self.tracks.items():
            try:
                blobs[name] = store.snapshot()
            except Exception as exc:
                self._swath_note(name, exc)
        # the EF swath: packed again only when it has changed (frames share the bytes)
        ef = None
        if self._ef_packed != self.efswath.version:
            ef, self._ef_packed = (self.efswath.pack(eng.t),), self.efswath.version
        radars = {r.icao: dict(r.latest) for r in self.radars}
        # the packing and compressing (most of a frame's time) on a thread of its own: the run goes on meanwhile.
        # Everything given to it is on the host and not written to again
        while self._frame_jobs and (self._frame_jobs[0].done() or len(self._frame_jobs) >= 4):
            self._frame_jobs.popleft().result()       # (never more than a few behind)
        self._frame_jobs.append(self._frame_pool.submit(self._pack_frame, fr, per, blobs, ef, radars))

    def _frame_zooms(self) -> list:
        """The tornado zooms now, as a map frame keeps them: the box, the vortex and the grid, without the track (the page
        makes it from the running zoom's, or from the frames')."""
        keys = ("x", "y", "size_km", "dx", "dz0", "box", "found", "waiting")
        out = []
        for z in self.engine.zooms:
            d = z.to_json()
            out.append({"id": z.id, **{k: d[k] for k in keys}})
        return out

    def _pack_frame(self, fr, per, blobs, ef, radars) -> None:
        """_make_frame's frame packed, compressed and added to the run's (its own thread, one frame at a time).
        ``ef``: (the EF swath's new bytes or None,), or None: as in the last frame."""
        try:
            self._add_frame(fr, per, blobs, ef, radars)
        except Exception:                             # a lost picture must not stop the run
            log.exception("map frame at %.0f s not packed", fr.t)

    def _frames_done(self) -> None:
        """Wait for the map frames still being packed."""
        while self._frame_jobs:
            self._frame_jobs.popleft().result()

    def _storm_motion_json(self) -> dict:
        """The storm motion the storm-relative maps use, for the page: u, v along the map's grid (m/s), the direction it
        comes from (deg from true north, as winds are given), the speed (m/s) and whose motion it is."""
        u, v = (float(c) for c in self.env.storm_motion)
        lon = self._turn_lon if self._turn_lon is not None else self.proj.lon0
        ue, ve = self.proj.to_earth(u, v, lon)
        return {"u": u, "v": v, "from": math.degrees(math.atan2(-ue, -ve)) % 360.0, "speed": math.hypot(u, v),
                "mover": "Bunkers left mover" if self.south else "Bunkers right mover"}

    def _add_frame(self, fr, per, blobs, ef, radars) -> None:
        for name, lst in per.items():
            sm = self._storm_motion_json() if name == "wspdsr" else None
            fr.products[name] = products.compress(products.pack_frame_product(fr.t, name, lst, sm))
        from . import okubo, swaths
        tracks = {}
        for dst, layers in blobs.items():
            if dst == "owtrack":
                blob = okubo.pack(fr.t, layers)
            else:
                tracks[dst] = tiles = swaths.map_tiles(layers, dst)
                blob = products.pack_frame_product(fr.t, dst, tiles) if tiles else None
            if blob is not None:
                fr.products[dst] = products.compress(blob)
        self.swath_tiles = (self.swath_tiles[0] + 1, tracks)
        if ef is not None:
            self._ef_blob = None if ef[0] is None else products.compress(ef[0])
        if self._ef_blob is not None:
            fr.products["efswath"] = self._ef_blob
        for icao, latest in radars.items():
            fr.radars[icao] = {m: products.compress(self._pack_polar(meta, arr)) for m, (meta, arr) in latest.items()}
        fr.size = sum(len(b) for b in fr.products.values()) + sum(
            len(b) for d in fr.radars.values() for b in d.values())
        self.frames.append(fr)
        self.frame_bytes += fr.size
        if self.frame_bytes > self.max_frame_bytes and len(self.frames) > 10:
            # thin the older half: drop every other frame
            keep = []
            half = len(self.frames) // 2
            for i, f in enumerate(self.frames):
                if i < half and i % 2 == 1:
                    self.frame_bytes -= f.size
                    continue
                keep.append(f)
            self.frames = keep

    def _frame_owned(self, p, prods) -> None:
        """Where patches overlap, the map shows each cell once, from the patch that owns it (overlap.py): drawn from
        both, a half see-through colour came out twice as strong, and the other patch's cells showed under a nest."""
        eng = self.engine
        own = eng._ovl.owned_mask(p) if eng._overlaps_now() else None
        if own is None:
            return
        import cupy as cp
        other = ~cp.asnumpy(own)
        for arr in prods.values():
            if arr.shape == other.shape:
                arr[other] = 0

    def _frame_nests(self, fields_cache, made, per):
        """The refinement nests' products on their own (finer) cells, after their parents' so the page draws them
        on top: each nest without its boundary frame (driven by the parent), trimmed to whole parent cells, and
        those cells blanked, in its parent and in any other grid of that level over the same ground, so no coarse
        grid shows through where the nest has no echo.  Outer levels first, so an inner nest blanks its outer
        nest's codes before they are packed.  Nests over the same ground: _nests_once."""
        from . import okubo
        from .nest import iter_levels
        drawn = {}
        for lv in iter_levels(self.engine.nests):           # (outer levels first)
            for n in lv.items:
                pr, r = n.parent_rect(), n.ratio
                par = next((p for p in lv._parents() if p.rect.contains(pr) and p.id in made), None)
                if par is None:
                    continue
                # parent cells hidden at its edge: its specified zone (the parent's values) and one cell more, in
                # whole parent cells -- it hid its whole boundary zone (6 cells, 4 km of a 500 m level under 2 km):
                # with its outer box twice its inner one's side, an outer zoom level showed almost nothing of its own
                m = -(-NEST_SHOW_FROM // r)
                if pr.nx <= 2 * m or pr.ny <= 2 * m:
                    continue
                try:
                    prods = products.patch_products(n.patch, fields_cache.get(n.patch.id))
                except Exception:
                    log.exception("nest %d map products", n.id)
                    continue
                made[n.patch.id] = prods
                dxn = n.patch.env.grid.dx
                pa = made[par.id]
                under = [g for g in lv._parents() if g.id in made]
                metas = {}
                for name, arr in prods.items():
                    if name not in pa:
                        continue
                    # Okubo-Weiss: from inside the whole boundary zone (okubo.EDGE).  The blend toward the parent's wind
                    # there makes deformation ~100 times the nest's own, a red frame round it
                    q = max(m, -(-okubo.EDGE // r)) if name in okubo.PRODUCTS else m
                    if pr.nx <= 2 * q or pr.ny <= 2 * q:
                        continue
                    f = q * r
                    if q not in metas:
                        meta = metas[q] = n.patch.to_json()
                        meta.update(x0=meta["x0"] + f * dxn, y0=meta["y0"] + f * dxn, x1=meta["x1"] - f * dxn,
                                    y1=meta["y1"] - f * dxn, nx=meta["nx"] - 2 * f, ny=meta["ny"] - 2 * f,
                                    nest=getattr(n.patch, "nest_level", 1), dx=dxn)
                    for g in under:
                        a0, b0 = pr.i0 + q - g.rect.i0, pr.j0 + q - g.rect.j0
                        if name in made[g.id]:
                            made[g.id][name][max(b0, 0):max(b0 + pr.ny - 2 * q, 0), max(a0, 0):max(a0 + pr.nx - 2 * q, 0)] = 0
                    shown = arr[f:arr.shape[0] - f, f:arr.shape[1] - f]
                    per.setdefault(name, []).append((metas[q], shown))
                    drawn.setdefault(name, []).append((metas[q], shown, r))
        for grids in drawn.values():
            if len(grids) > 1:
                self._nests_once(grids)

    @staticmethod
    def _nests_once(grids) -> None:
        """One product of the nests [(meta, codes, ratio)], each spot left in one of them: the innermost level there,
        and of that level the nest it is deepest inside, as on the radar (radar._own_share)."""
        for k, (m, codes, _) in enumerate(grids):
            x = m["x0"] + (np.arange(codes.shape[1]) + 0.5) * m["dx"]
            y = m["y0"] + (np.arange(codes.shape[0]) + 0.5) * m["dx"]

            def depth(g):
                q, _, r = g
                side = min(q["x1"] - q["x0"], q["y1"] - q["y0"])
                ramp = max(min(3.0 * q["dx"] * r, 0.2 * side), q["dx"] * r)
                return np.minimum(np.minimum(x - q["x0"], q["x1"] - x)[None, :],
                                  np.minimum(y - q["y0"], q["y1"] - y)[:, None]) / ramp
            mine = depth(grids[k])
            for j, g in enumerate(grids):
                q = g[0]
                if (j == k or q["nest"] < m["nest"] or q["x0"] >= m["x1"] or q["x1"] <= m["x0"]
                        or q["y0"] >= m["y1"] or q["y1"] <= m["y0"]):
                    continue
                d = depth(g)
                codes[(d > 0) & ((q["nest"] > m["nest"]) | (d > mine) | ((d == mine) & (j < k)))] = 0

    def _yield_wanted(self) -> bool:
        """Whether _yield_lock would let the page's requests in now (some waiting, not let in too recently)."""
        lk = self.lock
        return (lk.waiting > 0 and lk.held_once()
                and time.perf_counter() - getattr(self, "_yielded", 0.0) >= self.YIELD_EVERY)

    def _yield_lock(self) -> None:
        """Between the nests' sub-steps (nest.Nests.step, Engine.yield_cb): the page's waiting requests let in, at
        most every YIELD_EVERY s.  A step with a tornado zoom down to ~10 m takes 10+ s of real time, and they only
        got the lock between steps: the Tornado 3-D view, asked twice a second, sat on "Loading..." that long.
        They read the levels as they are mid-step (the coarser grids already at the step's end)."""
        lk = self.lock
        if lk.waiting <= 0 or not lk.held_once():
            return
        now = time.perf_counter()
        if now - getattr(self, "_yielded", 0.0) < self.YIELD_EVERY:
            return
        self._yielded = now
        lk.release()
        try:
            lk.hand_over(limit=1.0)
        finally:
            lk.acquire()

    YIELD_EVERY = 0.08

    def _ef_step(self) -> None:
        """The EF swath (efswath.py) after each model step: the fine grids' wind round the tornadoes followed,
        each moved on at its motion since the last radar refresh."""
        eng = self.engine
        grids = [p for p in eng.patches + eng.nest_patches() if p.env.grid.dx <= rd.VORTEX_DX]
        if not grids and not self.efswath.bufs:
            return
        tk = self.tornadoes
        age = max(0.0, eng.t - tk.t) if tk.t is not None else 0.0
        tors = [(c.x + c.vx * age, c.y + c.vy * age) for c in tk.items if c.found]
        # and the tornado zoom's own vortex (its pressure minimum, searched every few seconds) while its wind is EF0
        # or more: the radar's tracker confirms a tornado only after a few refreshes and can lose one for a moment,
        # and the swath had a gap there -- the first ~100 s of an EF5's path (test run 2026-11-10)
        tz = getattr(eng, "tornado", None)
        got = getattr(tz, "found", None) if tz is not None else None
        if got is not None and float(got[6]) >= rd.EF_WIND[0]:
            tors.append((float(got[3]), float(got[4])))
        try:
            self.efswath.step(grids, tors)
        except Exception as exc:              # (out of memory included) never the run's end
            if not getattr(self, "_ef_failed", False):
                self._ef_failed = True
                log.warning("EF swath: %s", exc)

    def _ow_add(self, patch) -> None:
        """A nest's winds into the swaths kept at every step (okubo.MinSwath, swaths.MaxSwath); never the run's end."""
        nests = self.engine.nest_patches()
        for name, store in self._step_swaths():
            try:
                store.add(patch, nests=nests)
            except Exception as exc:          # (out of memory included)
                self._swath_note(name, exc)

    def _step_swaths(self) -> tuple:
        return (("owtrack", self.owswath), ("windtrack", self.tracks["windtrack"]), ("vorttrack", self.tracks["vorttrack"]))

    def _swath_step(self, name, store, own, nests) -> None:
        eng = self.engine
        cp_ = eng._checkpoint
        try:
            store.step(eng.t, own, {p.id for p in eng.patches + eng.nest_patches()}, cp_[0] if cp_ is not None else None,
                       nests)
        except Exception as exc:
            self._swath_note(name, exc)

    def _ow_step(self) -> None:
        """Those swaths after each model step: the run's own patches (the nests come by sub-step)."""
        for name, store in self._step_swaths():
            self._swath_step(name, store, self.engine.patches, self.engine.nest_patches())

    def _swath_note(self, name, exc) -> None:
        failed = self.__dict__.setdefault("_swath_failed", set())
        if name not in failed:
            failed.add(name)
            log.warning("swath %s: %s", name, exc)

    def _update_swaths(self):
        """Every SWATH_EVERY s of model time: the storm tracks (run-max 2-5 km UH) of the run's grid and its nests, and
        the strongest UH on the run's own grid (when and where) for the page, the placefile and the Log."""
        import cupy as cp
        eng, dx = self.engine, self.env.grid.dx
        t = eng.t
        while self.uh_peaks and self.uh_peaks[-1]["t"] > t:      # from a run a rollback discarded
            self.uh_peaks.pop()
        best = None
        store = self.tracks["uhtrack"]
        nests = [q for q in eng.nest_patches() if float(q.env.z_w[-1]) >= 5000.0]     # (a lower one has no such helicity)
        self._swath_step("uhtrack", store, eng.patches, nests)
        for p in nests:
            try:
                store.add(p, nests=nests)
            except Exception as exc:
                self._swath_note("uhtrack", exc)
        fields, store.fields = store.fields, {}
        for p in eng.patches:
            r, uh = p.rect, fields.get(p.id)
            if uh is None:
                continue
            k = int(cp.argmax(uh))
            v = float(uh.ravel()[k])
            if math.isfinite(v) and (best is None or v > best[0]):
                j, i = divmod(k, r.nx)
                best = (v, p.world_x0() + (i + 0.5) * dx, p.world_y0() + (j + 0.5) * dx)
        try:
            self.efswath.flush()
        except Exception:                     # the EF swath must never stop the run
            log.exception("EF swath flush failed")
        self._next_swath = t + SWATH_EVERY
        prev = self.uh_peaks[-1]["value"] if self.uh_peaks else 0.0
        if best is None or best[0] <= prev:
            return
        v, x, y = best
        self.uh_peaks.append({"value": v, "t": t, "x": x, "y": y})
        if v >= 500.0 and v // 500 > prev // 500:
            eng.note("storm", f"run-max 2-5 km UH {v:.0f} m2/s2, at ({x / 1000:.0f}, {y / 1000:.0f}) km")

    @staticmethod
    def _pack_polar(meta, arr) -> bytes:
        hj = json.dumps(meta).encode()
        pad = (-(4 + len(hj))) % 4
        return len(hj + b" " * pad).to_bytes(4, "little") + hj + b" " * pad + np.ascontiguousarray(arr).tobytes()

    # ------------------------------------------------------------ status
    PACE_WINDOW = 20.0      # s of wall time the page's "x real time" is measured over

    def _pace(self, t: float) -> None:
        """(wall, model time) now, the last PACE_WINDOW s of them kept: the run's real speed, everything
        between the model steps included (radar sweeps, frames, re-fitted patches, warnings)."""
        h = self.__dict__.setdefault("_pace_hist", collections.deque())
        now = time.perf_counter()
        if h and t < h[-1][1]:                   # a rollback took the clock back
            h.clear()
        h.append((now, t))
        while len(h) > 2 and now - h[1][0] >= self.PACE_WINDOW:
            h.popleft()

    # ---------------------------------------------------------------- the run-ahead buffer (runahead.py)
    def ra_on(self) -> bool:
        """The run-ahead buffer in use: on in the settings, chase mode open (it asked for something lately) and the
        run capped at a speed (uncapped, there is no clock to be ahead of)."""
        cfg = self.settings.get("run_ahead") or {}
        if not cfg.get("on", True) or self.engine is None:
            return False
        lim = float(self.settings.get("speed_limit", 0.0) or 0.0)
        return lim > 0.0 and self.tape.active()

    def ra_lead(self, lim: float) -> float:
        """Model seconds the model may run ahead of the display clock (0 with the buffer off)."""
        if lim <= 0.0 or not self.ra_on():
            return 0.0
        from .runahead import LEAD, LEAD_MODEL_MAX
        wall = float((self.settings.get("run_ahead") or {}).get("lead", LEAD) or LEAD)
        return min(max(wall, 0.0) * lim, LEAD_MODEL_MAX)

    def ra_fill(self):
        """How full the run-ahead buffer is (0..1: the model's lead over what is shown, of the most it may have), or
        None with the buffer off -- the speed target aims a little over its target while it is short."""
        if not self.ra_on() or self.engine is None:
            return None
        most = self.ra_lead(float(getattr(self, "_last_lim", 0.0) or 0.0))
        if most <= 0.0:
            return None
        return max(0.0, float(self.engine.t) - self.display_t()) / most

    # ---------------------------------------------------------------- this PC's own chase page (speedgov.HOST_PAGE_SHARE)
    HOST_PAGE_STALE = 15.0      # s after the page's last "I'm driving" poll (it polls every 4 s) that it still counts

    def note_host_page(self) -> None:
        """This PC's chase page is open, visible and driving (its /api/state poll said so, server.py): the speed target
        leaves room on the card for its WebGL while that keeps coming."""
        self.host_page_at = time.monotonic()

    def note_chase_page(self) -> None:
        """This PC's chase page is open and visible (its /api/state poll, server.py): GPU usage balanced (_gpu_mode)."""
        self.chase_page_at = time.monotonic()

    def host_page_on(self) -> bool:
        """The room for this PC's chase page in use: on in the settings and the page heard from within
        HOST_PAGE_STALE s (a tab hidden or closed stops saying so, and the governor plans for the whole step again)."""
        cfg = dict(DEFAULT_SETTINGS["host_page"], **(self.settings.get("host_page") or {}))
        if not cfg.get("on", True):
            return False
        at = float(getattr(self, "host_page_at", 0.0) or 0.0)
        return at > 0.0 and time.monotonic() - at <= self.HOST_PAGE_STALE

    def _gpu_mode(self, apply: bool = True) -> str:
        """GPU usage (engine.GPU_MODES): "max" when the settings allow it and this PC's own chase page is not open
        (note_chase_page: open and visible, single player or hosting, whatever the room-for-the-page switch says), else
        "balanced".  A change is put to work on the engine at once and noted."""
        from . import engine as engmod
        g = dict(DEFAULT_SETTINGS["gpu"], **(self.settings.get("gpu") or {}))
        at = max(float(getattr(self, "chase_page_at", 0.0) or 0.0), float(getattr(self, "host_page_at", 0.0) or 0.0))
        page = at > 0.0 and time.monotonic() - at <= self.HOST_PAGE_STALE
        want = "max" if g.get("max", True) and not page else "balanced"
        if self.engine is not None:
            self.engine.hand_max = bool(g.get("max", True))
        if engmod.set_gpu_mode(want) and apply and self.engine is not None:
            what = self.engine.apply_gpu_mode()
            why = ("this PC's chase page is open, so it keeps room on the card" if page and g.get("max", True)
                   else "this PC's chase page is closed" if want == "max" else "set in the Domain tab")
            self.engine.note("memory", f"GPU usage {'maximum' if want == 'max' else 'balanced'} ({why}): {what}")
        return want

    def display_t(self) -> float:
        """The model time shown: the pacing clock (model0 + wall seconds x the speed cap), never past the model; the
        model's own time with the buffer off."""
        eng = self.engine
        if eng is None:
            return 0.0
        t = float(eng.t)
        if not self.ra_on():
            self._disp = None
            return t
        lim = float(getattr(self, "_last_lim", 0.0) or 0.0)
        if lim <= 0.0:
            self._disp = None
            return t
        now = time.perf_counter()
        d = min(self._model0 + (now - self.wall_start) * lim, t)
        # (never faster than the speed cap: behind, the model races to catch up -- the pacer's RT_CATCHUP -- and what
        # was shown raced with it, over real time now and then; the race goes into the buffer instead)
        with self._disp_lock:
            last = getattr(self, "_disp", None)
            if last is not None and last[1] <= t + 1e-6:
                d = max(min(d, last[1] + (now - last[0]) * lim), last[1])
            self._disp = (now, d)
        return d

    def real_speed(self) -> float:
        h = getattr(self, "_pace_hist", None)
        if not h or len(h) < 2 or self.status != "running":
            return 0.0
        (w0, t0), (w1, t1) = h[0], h[-1]
        # up to now, not the last step: a run stuck between steps shows it
        return (t1 - t0) / max(time.perf_counter() - w0, 1e-6)

    def info(self) -> dict:
        eng = self.engine
        d = {
            "run_id": self.run_id, "status": self.status, "error": self.error,
            "settings": self.settings, "diag": self.diag, "sounding": self.sounding.to_json(),
            "proj": self.proj.to_json(), "speed": self.speed,
            "frames": len(self.frames), "display_radar": self.display_radar,
            "radars": [r.to_json() for r in self.radars],
            "zones": [z.to_json() for z in self.zones],
            "nudger_plans": [dict(n, sent=n["id"] in self._plans_done) for n in self.nudger_plans],
            "boundaries": [b.to_json() for b in self.boundaries],
            "drylines": self._dryline_json() if self.env is not None else [],
            "nest_ms": dict(getattr(self.engine, "nest_ms", {}) or {}) if self.engine is not None else {},
            "overlap_nests": bool(getattr(self.engine, "overlap_nests", False)) if self.engine is not None else False,
            "speed_target": self.gov.to_json() if self.gov is not None else None,
            "profile": getattr(self, "last_profile", None),
            "profiling": bool(__import__("arhtmodelviewer.profiler", fromlist=["PROF"]).PROF.on),
            "realtime": {"on": self._realtime_on(), "lag_s": round(float(self.rt_lag), 1),
                         "speed": round(self.real_speed(), 3),
                         "capacity": round(float(getattr(self.gov, "speed_now", 0.0) or 0.0), 3) if self.gov else None,
                         "at_limit": bool(getattr(self.gov, "limit", False)) if self.gov else False,
                         "fields_every": float(self._fields_every),
                         "paced": self._pacer.to_json() if self._pacer is not None else None},
            "grid_auto": self.settings.get("grid_auto"),
            "grid_dx": float(self.env.grid.dx) if self.env is not None else None,
            "domain_scale": float(getattr(self.engine, "domain_scale", 1.0)) if self.engine is not None else 1.0,
            "auto_zoom": dict(self.settings.get("auto_zoom") or {}, status=self._az_status,
                              mine=bool(self._az_zooms), zooms={str(k): v["storm"] for k, v in self._az_zooms.items()},
                              storm=next(iter(self._az_zooms.values()))["storm"] if self._az_zooms else None),
            "lows": [lo.to_json(self.boundaries) for lo in self.lows],
            "chase_record": self.chase_rec.status(),
            "place_note": self.place_note,
            "uh_peak": self.uh_peaks[-1] if self.uh_peaks else None,
        }
        if self.syn_progress is not None:
            d["synoptic_progress"] = {"fraction": self.syn_progress[0], "message": self.syn_progress[1]}
        if self.synoptic is not None:
            d["synoptic"] = self._syn_summary or {"scenario": self.synoptic.scenario_note, "fronts": [],
                                                  "centres": []}
        if eng is not None:
            d.update(eng.status())
            # the engine's "speed" is its last model step's alone; the page shows the run's real one
            d["step_speed"] = d.get("speed", 0.0)
            d["speed"] = self.real_speed()
            d["starts"] = [s.to_json() for s in eng.starts]
            d["events"] = eng.events[-80:]
            d["start_ms"] = self.start_ms
            d["model_ms"] = self.start_ms + int(eng.t * 1000)
            if self.ra_on():
                dt_ = self.display_t()
                d["run_ahead"] = {"lead": round(float(eng.t) - dt_, 1), "model_t": float(eng.t),
                                  "max": self.ra_lead(float(getattr(self, "_last_lim", 0.0) or 0.0))}
                d["t"] = dt_
                d["model_ms"] = self.start_ms + int(dt_ * 1000)
            d["dx"] = self.env.grid.dx
            d["grid"] = self.env.describe()
            d["gpu_bytes"] = gpu_held()
            d["ground_fixed"] = getattr(self, "ground_fixed", False)
            dm = getattr(self.engine, "domain_motion", None) if self.engine is not None else None
            d["domain_motion"] = list(dm) if dm is not None else None
            d["domain_still"] = bool(self.engine is not None and self.engine.opt.still)
            d["tornado_tracks"] = self.tornado_tracks()
            d["cyclones"] = [self._cyclone_json(c) for c in self.cyclones]
            d["wild"] = {"winter": self.winter is not None, "fire": self.fire is not None and self.fire.fire is not None}
            d["warnings"] = self.warnings.to_json()
            d["metars_version"] = self.metars.version
        self._cached_info = d
        return d
