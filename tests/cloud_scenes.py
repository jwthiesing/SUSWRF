"""The fixed scenes of tests/cloud_suite.py: which weather (packets), camera, sun and frames.  Data, no renderer code.

Weather, all of it deterministic, cached as the exact bytes the page gets:
  snap   a saved volume history of a real run (output/runs/*/vol3d/t*.npz): real model cloud and rain, NO wind (history
         files hold none), so the cloud stands still.  keep: only these grids (0 = the parent), to compare nests.
  rec    a chase recording of a real run: real cloud, rain and wind through chaserec.Replay, as the game replays it
  made   tests/chase_mature.py's analytic tornado on model grids, packed by the real volume.extract, with wind
  td     the game's own test drive storm (testdrive-storm.js; made up, not the model)
Positions are m from the box's centre (x east, y north); az: degrees clockwise from north.
"""
# (the runs of the PC these tests were made on; elsewhere point R and the scenes at runs of your own)
R = 'D:/SUSWRF/patches/3.%s/output/runs/%s'
def snap(v, run, t, at, keep=None):
    d = dict(kind='snap', path=R % (v, run) + f'/vol3d/t{t:07d}.npz', at=at)
    return dict(d, keep=keep) if keep is not None else d
def rec(t): return dict(kind='rec', run=R % ('4.5', '20261219-211534'), t=t, at=[46e3, 33e3])
def made(t, k, **kw): return dict(kind='made', t=t, k=k, **kw)
def td(t, mode='always'): return dict(kind='td', t=t, mode=mode)

SUPER = snap('4.4', '20261219-184741', 1803, [16000, 31000])       # 500 m grid, one strong updraft
HP = snap('4.4', '20261219-192704', 2163, [-4000, 15000])          # 500 m, rain wrapped round the low-level vortex
LP = snap('4.4', '20261219-191933', 1026, [-36000, 8000])          # 1 km, young, little rain (the driest strong one saved)
CU = snap('4.4', '20261219-183910', 486, [-14300, -11400])         # 1 km, the first bubble
CB = snap('4.7', '20261221-004141', 4146, [40000, 42000])          # 1 km, cumulus streets and a tower going up
MULTI = snap('4.4', '20261219-184741', 5283, [82000, 67000])       # 1 km, several updrafts
NEST = snap('4.4', '20261219-190835', 3306, [26293, 36681])        # 1000 / 167 / 56 / 28 m, strong vortex, base ~400 m
GROUND = snap('4.7', '20261221-004141', 9037, [143382, 96766])     # 1000 / 333 / 111 / 56 m, condensed to the ground
ROT = snap('4.4', '20261219-193414', 5946, [23214, 114515])        # 1000 / 333 / 111 / 37 m
DUSK = dict(density=1, rain=4, detail=1, relief=.35, haze=600, contrast=1.55, bounce=2.8, nestStep=1)
DAY, LOW, SET = (235, 38), (262, 9), (268, 2)

def polar(az, d):
    import math
    return [d * math.sin(math.radians(az)), d * math.cos(math.radians(az))]

def still(pk, az, d, look, sun=DAY, at=(0, 0), **kw):
    e = polar(az, d)
    return dict(ev=[[0, pk, 0]], eye=[at[0] + e[0], at[1] + e[1], kw.pop('h', 3)], look=[*at, look], sun=sun,
                frames=52, shots=[48, 49, 50, 51], **kw)

def moving(pks, every, az, d, look, sun=DAY, at=(0, 0), frames=None, shots=None, **kw):
    """pks: one packet after another, each blended over `every` frames as the game does."""
    e, ms = polar(az, d), 1000 * every / 60
    ev = [[0, pks[0], 0]] + [[2 + every * i, p, ms] for i, p in enumerate(pks[1:])]
    n = frames or 2 + every * (len(pks) - 1)
    return dict(ev=ev, eye=[at[0] + e[0], at[1] + e[1], kw.pop('h', 3)], look=[*at, look], sun=sun, frames=n,
                shots=shots or list(range(n - 12, n)), **kw)

run12 = lambda a: list(range(a, a + 12))
S = {
 'storm': dict(                                                     # storm-scale structure, all real runs
  cumulus=still(CU, 160, 11e3, 2500),
  towering=still(CB, 215, 26e3, 5000),
  supercell=still(SUPER, 150, 27e3, 5500),
  supercell_tele=still(SUPER, 150, 27e3, 6500, fov=.42),
  hp=still(HP, 125, 15e3, 2200),
  lp=still(LP, 170, 17e3, 4500),
  anvil_far=still(SUPER, 170, 46e3, 7000, fov=.8),
  anvil_under=still(SUPER, 80, 30e3, 9000, at=(4e3, 0)),
  multicell=still(MULTI, 165, 32e3, 5000),
  aerial=still(SUPER, 160, 34e3, 7000, h=9000)),
 'base': dict(                                                      # below the base and at the tornado, real nests
  wallcloud=still(NEST, 150, 5200, 900, wind=60),
  base_up=still(SUPER, 150, 7e3, 3000),
  partial=still(NEST, 150, 1900, 420, wind=60),
  touchdown=still(GROUND, 185, 3600, 600, wind=70),
  wedge_near=still(GROUND, 185, 1700, 450, wind=70),
  rotation37=still(ROT, 150, 3300, 700, wind=60),
  rain_core=still(NEST, 200, 3000, 500, at=(1500, 7500), rain=.8),
  nest_parent=still(dict(NEST, keep=[0]), 150, 5200, 900),
  nest_one=still(dict(NEST, keep=[0, 1]), 150, 5200, 900),
  nest_two=still(dict(NEST, keep=[0, 1, 2]), 150, 5200, 900)),
 'light': dict(
  backlit=still(SUPER, 90, 27e3, 5500, sun=(268, 16)),
  lowsun_front=still(SUPER, 250, 27e3, 5500, sun=LOW),
  lowsun_side=still(SUPER, 160, 27e3, 5500, sun=LOW),
  sunset=still(SUPER, 160, 27e3, 5500, sun=SET),
  sunset_base=still(NEST, 110, 5200, 900, sun=SET, wind=60),
  night_moon=still(SUPER, 150, 27e3, 5500, sun=(300, -20), moon=(150, 40, .9)),
  night_base=still(NEST, 150, 5200, 900, sun=(300, -20), moon=(150, 40, .9), wind=60),
  night_flash=dict(still(SUPER, 150, 27e3, 5500, sun=(300, -20)), flash=[48, 0, 0, 7000, 30], shots=[46, 47, 48, 49, 50, 51]),
  day_bolt=dict(still(NEST, 150, 9000, 1300), flash=[48, 2500, 5000, 2500, 30], bolt=[2500, 5000, 1100], shots=[46, 47, 48, 49, 50, 51])),
 'dusk': dict(                                                      # a low and a set sun, with a player's settings from bug reports
  dusk_away=still(SUPER, 160, 7e3, 3500, sun=(155, -3), view=DUSK),        # the sun behind the eye, under the base
  dusk_toward=still(SUPER, 335, 14e3, 3500, sun=(155, -3), view=DUSK),     # looking at where it set
  dusk_side=still(SUPER, 65, 27e3, 5500, sun=(155, -3), view=DUSK),
  low3_toward=still(SUPER, 335, 27e3, 4500, sun=(155, 3), view=DUSK),
  low3_away=still(SUPER, 155, 27e3, 4500, sun=(155, 3), view=DUSK),
  low8_side=still(SUPER, 65, 27e3, 5500, sun=(155, 8), view=DUSK),
  sky3=still(SUPER, 0, 44e3, 16e3, at=(38e3, 0), sun=(0, -3), view=DUSK),   # mostly clear sky, away from the storm
  sky2=still(SUPER, 0, 44e3, 16e3, at=(38e3, 0), sun=(0, 2), view=DUSK),
  sky6=still(SUPER, 0, 44e3, 16e3, at=(38e3, 0), sun=(0, -6), view=DUSK),
  near_face=still(SUPER, 155, 9e3, 4500, sun=(155, 6), view=DUSK),         # a sunlit face close by: grain shows most here
  near_edge=still(SUPER, 200, 10e3, 4500, sun=(120, 8), view=DUSK),
  noon_base=still(SUPER, 160, 7e3, 3500, view=DUSK)),
 'motion': dict(                                                    # consecutive frames; the recording has the model's wind
  replay1=moving([rec(4200 + i) for i in range(4)], 60, 150, 11e3, 1800, shots=run12(116)),
  replay8=moving([rec(4200 + 8 * i) for i in range(4)], 60, 150, 11e3, 1800, shots=run12(116)),
  replay60=moving([rec(4080 + 60 * i) for i in range(4)], 60, 150, 14e3, 2500, shots=run12(116)),
  nest_enter=moving([rec(t) for t in (3810, 3821, 3832, 3843)], 60, 150, 11e3, 1800, shots=[60, 61, 62, 63, 90, 120, 121, 122, 123, 124, 125, 150, 178]),
  drive=dict(still(NEST, 150, 5200, 900, wind=60), drive=30, shots=run12(40)),
  pan=dict(still(NEST, 150, 5200, 900, wind=60), pan=.6, frames=60, shots=run12(44)),
  zoom=dict(still(SUPER, 150, 27e3, 5500), zoom=.35, frames=60, shots=run12(44))),
 'made': dict(                                                      # made-up storms: tornado shapes no saved run has
  rope=moving([made(4 * i, .6) for i in range(2)], 60, 135, 1500, 450, shots=run12(48), wind=30),
  cone=moving([made(4 * i, .7) for i in range(2)], 60, 135, 1500, 450, shots=run12(48), wind=45),
  spin=moving([made(4 * i, .95) for i in range(2)], 60, 135, 1100, 400, shots=run12(48), wind=60),
  twin=moving([made(4 * i, .85, twin=True) for i in range(2)], 60, 139, 2270, 500, shots=run12(48), wind=55),
  wrap=moving([made(4 * i, .85, wrap=True) for i in range(2)], 60, 135, 2100, 400, shots=run12(48), wind=55),
  td_storm=still(td(2700), 150, 26e3, 5500),
  td_wedge=still(td(2700), 115, 2300, 500, wind=95)),
}
for v in S['dusk'].values(): v.update(frames=16, shots=[14, 15])     # (stills with temporal clouds off: settled at once)
BENCH = ['supercell', 'hp', 'base_up', 'anvil_under', 'wallcloud', 'partial', 'rain_core', 'night_flash', 'drive', 'spin']
BENCH_SMALL = ['supercell', 'base_up', 'wallcloud', 'partial', 'spin']
ALL = {k: v for g in S.values() for k, v in g.items()}
