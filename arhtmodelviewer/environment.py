"""The storm environment on ArWen's (gpuwm) grid.

One ``Environment`` holds everything every patch of a run shares: the
stretched vertical coordinate, gpuwm's hydrostatic base state built from the
sounding, the environment wind profile, Coriolis, and the physics settings.
Its ``run_config`` mirrors the April 27 2011 ArWen 1 km run (Morrison
two-moment with hail-like rimed ice, 5th-order horizontal / 3rd-order
vertical advection, positive-definite moisture, monotonic 6th-order filter,
w-damping, implicit Rayleigh damping aloft, epssm 0.5) with WRF's idealized
open lateral boundaries (em_quarter_ss: radiative + emdiv) and a 1.5-order
TKE closure in place of the real-data PBL scheme.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
import time

BATCH_SIDES = False       # (measured slower on a real dryline run, 2026-11-19: off) a boundary frame's four sides' air masses in one call each (environment.airmass_sides)
STRIP_AIR = True          # a re-fit's new patch: the air masses worked out only on the newly covered strip (new_state keep)
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .sounding import CP, G, KAPPA, P0, Sounding, qv_sat

OMEGA = 7.292e-5


# ------------------------------------------------------------ grid presets
@dataclass(frozen=True)
class GridSpec:
    """Horizontal spacing, levels and time step for one model grid."""
    dx: float                  # m
    nz: int                    # half levels
    dz_bot: float              # lowest layer depth (m)
    dz_top: float              # deepest layer (m)
    dt: float                  # longest time step (s); adaptive dt stays at or below it
    sound: int = 6             # acoustic substeps per step (even)
    diff6: float = 0.04        # WRF diff_6th_factor
    ztop: float = 20000.0

    @property
    def label(self) -> str:
        return f"{self.dx / 1000:g} km" if self.dx >= 1000 else f"{self.dx:g} m"


# No extra 6th-order filter at storm-resolving spacing (WRF em_quarter_ss and CM1
# leave it off; the 5th-order advection is diffusive enough).  With ArWen's
# real-data 0.08 the OUN 1999 supercell lost its mesocyclone ~40 min sooner.
# The 650, 450 and 350 m grids sit between their neighbours: levels, lowest and deepest
# layer interpolated, the time step 6 s per km like every grid.
GRID_PRESETS = {
    "3km": GridSpec(3000.0, 45, 80.0, 700.0, 18.0, 6, 0.12),
    "2km": GridSpec(2000.0, 50, 60.0, 600.0, 12.0, 6, 0.12),
    "1.5km": GridSpec(1500.0, 50, 60.0, 550.0, 9.0, 6, 0.0),
    "1km": GridSpec(1000.0, 50, 50.0, 500.0, 6.0, 6, 0.0),
    "750m": GridSpec(750.0, 56, 40.0, 450.0, 4.5, 8, 0.0),
    "650m": GridSpec(650.0, 60, 36.0, 430.0, 3.9, 8, 0.0),
    "500m": GridSpec(500.0, 64, 30.0, 400.0, 3.0, 8, 0.0),
    "450m": GridSpec(450.0, 68, 28.0, 380.0, 2.7, 8, 0.0),
    "350m": GridSpec(350.0, 74, 24.0, 340.0, 2.1, 8, 0.0),
    "250m": GridSpec(250.0, 80, 20.0, 300.0, 1.5, 8, 0.0),
    # LES spacing (pair with no PBL scheme: the built-in core, or a suite with physics.les): the 250 m
    # grid's progression carried on, 6 s per km
    "200m": GridSpec(200.0, 86, 18.0, 280.0, 1.2, 8, 0.0),
    "150m": GridSpec(150.0, 92, 15.0, 260.0, 0.9, 8, 0.0),
    "100m": GridSpec(100.0, 100, 12.0, 240.0, 0.6, 8, 0.0),
}


def stretched_levels(nz: int, ztop: float, dz_bot: float, dz_top: float) -> np.ndarray:
    """Heights of the nz+1 w levels: layers grow geometrically from dz_bot to
    at most dz_top, then stay uniform, scaled to end exactly at ztop."""
    def total(r, cap):
        dz = np.minimum(dz_bot * r ** np.arange(nz), cap)
        return dz, dz.sum()

    cap = dz_top
    while total(1.25, cap)[1] < ztop:
        cap *= 1.1
    lo, hi = 1.0, 1.25
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if total(mid, cap)[1] < ztop:
            lo = mid
        else:
            hi = mid
    dz, s = total(hi, cap)
    dz = dz * (ztop / s)
    return np.concatenate([[0.0], np.cumsum(dz)])


# --------------------------------------------------------------- physics
@dataclass(frozen=True)
class PhysicsOptions:
    mp_physics: int = 10            # 10 = Morrison 2-moment (ArWen April 27)
    morr_rimed_ice: int = 1         # 1 = hail-like rimed ice
    # 2 = 1.5-order TKE (WRF em_quarter_ss / CM1 sgsmodel=1).  Not 4: without a PBL
    # scheme WRF's vertical_diffusion_2 uses the horizontal Smagorinsky K as the
    # vertical momentum K (xkmv = xkmh, hundreds of m2/s at 1 km), explicit across
    # the 50 m lowest layer -- unstable (K dt / dz^2 > 0.5) under strong cold pools.
    km_opt: int = 2
    c_k: float = 0.10               # TKE mixing constant: CM1's Deardorff c_m = 0.1 (WRF default 0.15 over-mixes 1-km storms)
    mix_isotropic: int = 0          # 1 = one mixing length (dx dy dz)^(1/3) instead of dx horizontally
    surface_drag: bool = True       # bulk drag on the lowest level (isfflx=0, tke_drag_coefficient)
    z0: float = 0.1                 # roughness length (m) for the drag coefficient
    coriolis: bool = True
    latitude: float = 35.0
    epssm: float = 0.2
    w_damping: int = 1
    zdamp: float = 5000.0
    dampcoef: float = 0.2
    # An ArWen physics suite (gpuwm's single-domain physics profiles): its PBL, surface
    # layer, land surface, radiation and microphysics replace the viewer's idealized
    # core (TKE closure, free-slip ground).  None = the built-in core with mp_physics.
    suite: str | None = None
    # LES with a suite: its PBL scheme off and the built-in core's 3-D TKE closure in its place (WRF
    # bl_pbl_physics=0, km_opt=2, diff_opt=2); the suite's surface layer, land and radiation stay.  The
    # built-in core has no PBL scheme anyway.
    les: bool = False
    # moisture, the other scalars and theta moved with the WENO scheme on the last Runge-Kutta stage, as CM1 ships
    # (advwenos=2).  Off: positive definite.  With it, 1 km test storms died within ~70 min (2026-12-26).
    weno_scalars: bool = False
    soil_moisture: float = 0.25    # volumetric (m3/m3), for land-surface suites
    vegetation: float = 50.0        # green vegetation fraction (%)
    landuse: int = 10               # MODIS-IGBP category (10 = grasslands)
    soil_type: int = 6              # STATSGO category (6 = loam)


# Every microphysics scheme ArWen (gpuwm 2.9.2) runs, by WRF number and by its name in the WRF Users' Guide (its physics page, "Microphysics Option
# Details and References"); 106 and 900 are not in there.
MICROPHYSICS = {
    1: "Kessler",
    2: "Purdue Lin",
    3: "WRF Single-moment 3-class (WSM3)",
    4: "WRF Single-moment 5-class (WSM5)",
    5: "Ferrier Eta",
    6: "WRF Single-moment 6-class (WSM6)",
    8: "Thompson et al.",
    9: "Milbrandt-Yau Double-moment 7-class",
    10: "Morrison Double-moment",
    16: "WRF Double-moment 6-class (WDM6)",
    18: "NSSL 2-moment scheme with hail and CCN prediction",
    24: "WRF Single-moment 7-class (WSM7)",
    28: "Thompson Aerosol-aware",
    38: "Thompson Hail/Graupel/Aerosol",
    50: "Morrison and Milbrandt Predicted Particle Property (P3)",
    51: "Morrison and Milbrandt Predicted Particle Property (P3-nc)",
    52: "Morrison and Milbrandt Predicted Particle Property (P3-2ice)",
    53: "Morrison and Milbrandt Predicted Particle Property (P3-3moment)",
    55: "Jensen ISHMAEL",
    106: "WSM6R (revised WSM6)",
    900: "TEMPO",
}
#: What the menu adds after a name.
MP_REMARKS = {
    9: "best without tables",
    10: "recommended",
    18: "very slow: ~15x; may set off stray cells",
    900: "double precision: very slow on this GPU",
}
# What the page offers: the current research-grade two-moment schemes, best first.  The single-moment and
# older schemes (Kessler, Lin, WSM3/5/6/6R/7, WDM6, Ferrier-Aligo) are left out as obsolete for storm-scale
# work.  NSSL is offered last, labelled slow: in this model it set off spurious cells across the domain and
# ran 15x slower (docs/PROGRESS.md, 2026-10-24).  A saved setup with one of the others still runs it.
MICROPHYSICS_MENU = (8, 9, 10, 18, 28, 38, 50, 51, 52, 53, 55, 900)
#: What a Mac cannot start: TEMPO's tables and library are not planned there.  P3's (50-53) are made by p3_mac.py.
#: Jensen-ISHMAEL (55) runs where its tables are (wrf_tables_mac.py); those of 38 are made when a run first asks for them (sim._hail_tables).
MP_NOT_ON_MAC = (900,)
#: Whose main kernel Apple's GPU language refuses (pointers of two kinds in one expression): the processor runs it.
MP_NOT_ON_METAL = (24,)


def mp_not_on_this_mac() -> tuple:
    root = Path(os.environ.get("GPUWM_ISHMAEL_TABLE_ROOT", ""))
    return MP_NOT_ON_MAC + (() if root.is_dir() and len(list(root.glob("ishmael-*.bin"))) == 3 else (55,))


def microphysics_menu(mac: bool) -> tuple[list, list]:
    """What the page offers on this machine, and the schemes only a saved setup still has: [{id, label}].  A Mac's menu leaves out what cannot
    start there; a setup made elsewhere that has one runs Milbrandt-Yau (sim._microphysics), and its label says so."""
    without = mp_not_on_this_mac() if mac else ()

    def label(k):
        if k in without:
            return f"{MICROPHYSICS[k]} - not on a Mac: runs Milbrandt-Yau"
        if mac and k in MP_NOT_ON_METAL:
            return f"{MICROPHYSICS[k]} - cannot run on a Mac's GPU, only its processor"
        if mac and k == 18:                       # (not 15x slower on a Mac's GPU: the page has its speed, mac_speeds)
            return f"{MICROPHYSICS[k]} (may set off stray cells)"
        return MICROPHYSICS[k] + (f" ({MP_REMARKS[k]})" if k in MP_REMARKS else "")
    menu = [k for k in MICROPHYSICS_MENU if k not in without]
    return ([{"id": k, "label": label(k)} for k in menu],
            [{"id": k, "label": label(k)} for k in MICROPHYSICS if k not in menu])

#: What a Mac's processor runs of a scheme or suite (by the start of the kernel's name), in the page's words.
MAC_CPU_PARTS = (("noah_column", "the Noah soil model"), ("cam_", "the CAM3 radiation"), ("satmedmf_", "the TKE-EDMF turbulence"),
                 ("rmcw_", "one cloud step of the RRTMG radiation"), ("kf_", "the Kain-Fritsch cumulus"), ("gf", "the Grell-Freitas cumulus"),
                 ("gd_", "the Grell-Devenyi cumulus"), ("wsm7", "the main part of WSM7"))
#: Its small change: the viewer's own two, and steps that take no time.
MAC_CPU_SMALL = ("arht_", "rls_radconst", "rla_probe", "rlw_probe", "rmcw_probe", "rp_probe")


def mac_speeds() -> dict:
    """{"mac": the Mac it was measured on, "core" / "suites" / "suites_3km": {id: {"x": times real time, "cpu": [what its processor runs]}}}, from
    tests/mac_speeds.py's file."""
    d = json.loads((Path(__file__).with_name("metal") / "speeds.json").read_text())
    for group in ("core", "suites", "suites_3km"):
        for v in d.get(group, {}).values():
            kernels = [k for k in v["cpu"] if not k.startswith(MAC_CPU_SMALL)]
            v["cpu"] = [words for start, words in MAC_CPU_PARTS if any(k.startswith(start) for k in kernels)]
    return d


# The default physics: the classic WRF CONUS suite (Thompson + YSU + MM5 surface layer + Noah + RRTMG).  In
# side-by-side 100-min runs of a classic supercell (2026-10-24) it kept the most realistic cold pools (RFD
# -3.6 to -4.3 K, FFD ~-3 K, as observed in tornadic supercells; the idealized core's RFD reached -8 K), a
# sustained low-level mesocyclone, a clear notch and the strongest hook, the fewest stray cells, and ran
# fastest; the HRRR suite (Thompson-aerosol + MYNN + RUC) looked as good but stopped on a radiation-timing
# check at 90 min.
RECOMMENDED_SUITE = "thompson-mp8-ysu-mm5-noah-rrtmg-legacy-v1"
_SUITE_MP = {28, 8, 900, 9, 10, 50, 18}

# Suite switches the viewer keeps its own values for (its grid presets, idealized flat world).
_SUITE_SKIP = {"moist", "top_lid", "terrain_opt", "diff_6th_factor", "diff_6th_opt", "diff_6th_slopeopt",
               "epssm", "mosaic_lu", "mosaic_soil", "usemonalb", "rdlai2d", "fractional_seaice"}


#: a suite's settings that only its cumulus scheme reads
_CUMULUS_ONLY = ("cudt_minutes", "maxiens", "maxens", "maxens2", "maxens3", "ensdim", "cu_diag", "cugd_avedx", "convtrans_avglen_m")


def physics_suites(menu: bool = False) -> list[dict]:
    """ArWen's physics suites: id, label, maturity and components (``menu``: only those whose microphysics
    is in MICROPHYSICS_MENU, what the page offers)."""
    from gpuwm.physics_compat import SINGLE_DOMAIN_PHYSICS_PROFILES, single_domain_runtime_switches
    from gpuwm.physics_registry import physics_registry
    reg = physics_registry()["templates"]
    out = []
    for pid in SINGLE_DOMAIN_PHYSICS_PROFILES:
        t = reg.get(pid, {})
        sw = single_domain_runtime_switches(pid)
        out.append({"id": pid, "label": t.get("label", pid), "maturity": t.get("maturity", ""),
                    "components": t.get("components", {}), "mp_physics": int(sw.get("mp_physics", 0)),
                    "surface": bool(sw.get("sf_sfclay_physics") or sw.get("bl_pbl_physics")),
                    "radiation": bool(sw.get("ra_lw_physics") or sw.get("ra_sw_physics"))})
    if menu:
        out = [s for s in out if s["mp_physics"] in _SUITE_MP and not (sys.platform == "darwin" and s["mp_physics"] in MP_NOT_ON_MAC)]
        for s in out:
            if s["id"] == RECOMMENDED_SUITE:
                s["label"] += " (best suite)"
    return out


# ----------------------------------------------------------- environment
SKIP_UNREAD = True      # leave out what gpuwm works out each step only for output this app never reads
ECLIPSE_DAYS = 10.0     # an eclipse this far ahead of the model's time keeps gpuwm's eclipse dimming on


def _no_total(cfg) -> None:
    """In place of a gpuwm running total nothing reads (Environment.attach_physics)."""


class Environment:
    """Sounding + grid + physics, and builders for gpuwm states on it."""

    def __init__(self, sounding: Sounding, grid: GridSpec,
                 physics: PhysicsOptions | None = None, motion=(0.0, 0.0)):
        from gpuwm.core.grid import make_base_state, make_vertical_coord

        self.sounding = sounding.cleaned()
        self.grid = grid
        self.physics = physics or PhysicsOptions()
        self.suite = None
        if self.physics.suite:
            from gpuwm.physics_compat import single_domain_runtime_switches
            self.suite = single_domain_runtime_switches(self.physics.suite)
            # the suite's own microphysics and closure; its surface layer does the drag
            self.physics = dataclasses.replace(
                self.physics, mp_physics=int(self.suite.get("mp_physics", self.physics.mp_physics)),
                km_opt=2 if self.physics.les else int(self.suite.get("km_opt", self.physics.km_opt)),
                surface_drag=False if self.suite.get("sf_sfclay_physics") else self.physics.surface_drag)
        self.start_time = None            # datetime (UTC) of model time 0, for radiation (set by the sim)
        self.latlon = None                # f(X, Y) -> (lat, lon) of ground points (set by the sim)
        self.longitude = -97.0
        theta_f, qv_f, u_f, v_f = self.sounding.profile_functions(ztop=grid.ztop + 5000.0)
        self.theta_f, self.qv_f, self.u_f, self.v_f = theta_f, qv_f, u_f, v_f

        # eta levels that land on the stretched heights of the dry base state
        zw = stretched_levels(grid.nz, grid.ztop, grid.dz_bot, grid.dz_top)
        p_surf = float(self.sounding.psfc)
        zf = np.append(np.arange(0.0, grid.ztop, 1.0), grid.ztop)
        zmid = 0.5 * (zf[:-1] + zf[1:])
        pi_s = (p_surf / P0) ** KAPPA
        pi = np.concatenate(([pi_s], pi_s - np.cumsum(G * np.diff(zf) / (CP * theta_f(zmid)))))
        p_of_z = P0 * pi ** (1.0 / KAPPA)
        p_top = p_of_z[-1]
        self._z_fine, self._p_fine = zf, p_of_z              # the sounding's pressure (Pa) at heights (m), dry
        self._follow_table = None                            # (follow)
        eta = (np.interp(zw, zf, p_of_z) - p_top) / (p_surf - p_top)
        eta[0], eta[-1] = 1.0, 0.0
        self.coord = make_vertical_coord(grid.nz, eta_levels=eta)
        self.base = make_base_state(self.coord, theta_f, p_surf=p_surf, ztop=grid.ztop)
        phb = np.asarray(self.base.phb, dtype=np.float64)
        self.z_w = phb / G                                   # (nz+1,) w-level heights
        self.z_h = 0.5 * (self.z_w[:-1] + self.z_w[1:])      # (nz,) half-level heights
        # The model grid moves with ``motion`` (CM1's umove/vmove): storms that travel
        # with it stay put on the grid instead of being smeared by advection across it.
        # Model winds are relative to the moving grid; u_ground/v_ground are the sounding's.
        self.motion = (float(motion[0]), float(motion[1]))
        self.u_ground = u_f(self.z_h)
        self.v_ground = v_f(self.z_h)
        self.u_env = self.u_ground - self.motion[0]
        self.v_env = self.v_ground - self.motion[1]
        # the grid's motion history: (start time, ground x, y of the grid origin then, mx, my)
        self._track = [(0.0, 0.0, 0.0, self.motion[0], self.motion[1])]
        self.offset = [0.0, 0.0]          # ground position of the grid origin now (m), set by the engine
        self.clock = 0.0                  # model time now (s), set by the engine
        self.airmass = None               # boundaries.AirMasses of the run (fronts, drylines, outflow)
        self.f = (2.0 * OMEGA * math.sin(math.radians(self.physics.latitude))
                  if self.physics.coriolis else 0.0)
        self.cd = self.drag_coefficient(self.physics.z0) if self.physics.surface_drag else 0.0
        # the viewer applies the drag itself (Engine._surface_drag): on the ground-relative wind, with
        # each column's own roughness when ``roughness`` is set (land cover); ArWen's own takes one
        # coefficient for the whole grid and the grid-relative wind
        self.own_drag = bool(self.cd > 0)
        self.roughness = None             # f(X, Y) -> z0 (m) at ground points, or None: physics.z0 everywhere
        self.terrain = None               # terrain.Terrain: patches get its ground (set by the sim; grid ground-fixed)
        self.env_column = None                                # filled by reference_columns()
        from .sounding import diagnostics
        self.diag = diagnostics(self.sounding)
        self.storm_motion = tuple(self.diag["rm"])            # Bunkers right mover (m/s)

    # --------------------------------------------------------- configs
    def run_config(self, nx: int, ny: int, dt: float | None = None, *, bc: str = "specified"):
        """gpuwm RunConfig for an nx x ny patch.

        ``bc``: "specified" (WRF real-data style specified + relaxation zone,
        driven by the undisturbed environment -- what patches use),
        "open" (WRF idealized radiative) or "periodic" (the reference column).
        """
        from gpuwm.config import RunConfig, validate_run_config

        g, ph = self.grid, self.physics
        cfg = RunConfig(
            nx=int(nx), ny=int(ny), nz=g.nz, dx=g.dx, dy=g.dx, ztop=g.ztop,
            dt=float(dt or g.dt), run_seconds=1.0e9, p_surf=float(self.sounding.psfc),
            time_step_sound=g.sound, epssm=ph.epssm, smdiv=0.1,
            emdiv=0.01 if bc == "open" else 0.0,
            damp_opt=3, zdamp=ph.zdamp, dampcoef=ph.dampcoef, w_damping=ph.w_damping,
            moist=True, mp_physics=ph.mp_physics, morr_rimed_ice=ph.morr_rimed_ice,
            h_mom_adv_order=5, v_mom_adv_order=5, h_sca_adv_order=5, v_sca_adv_order=5,
            momentum_adv_opt=1, moist_adv_opt=4 if ph.weno_scalars else 1, scalar_adv_opt=3 if ph.weno_scalars else 1,
            diff_opt=2, km_opt=ph.km_opt, c_s=0.25, c_k=ph.c_k, mix_isotropic=ph.mix_isotropic,
            diff_6th_opt=2, diff_6th_factor=g.diff6, diff_6th_slopeopt=1, diff_6th_thresh=0.1,
            isfflx=0, tke_drag_coefficient=0.0 if self.own_drag else float(self.cd), tke_heat_flux=0.0,
            open_x=bc == "open", open_y=bc == "open",
            specified=bc == "specified", spec_bdy_width=5, spec_zone=1, relax_zone=4,
            output_interval_s=1.0e9, case="arhtmodelviewer",
            # gpuwm's HAILCAST hail-size diagnostic off: nothing here reads it and it never feeds back on the storm,
            # but it cost mature 1 km storms ~12 % of their speed (-1 = gpuwm's automatic: on up to 4 km)
            hailcast_opt=0,
            # Thompson's record of the cloud water that settles out (CLOUDNC): nothing here reads it, and gpuwm
            # documents it as output only
            thompson_cloud_surface_booking=not SKIP_UNREAD,
            ra_sw_eclipse=int(not SKIP_UNREAD or self._eclipse_near()),
        )
        if self.suite:
            sw = {k: v for k, v in self.suite.items() if k not in _SUITE_SKIP and hasattr(cfg, k)}
            if g.dx < 3000.0:
                sw["cu_physics"] = 0                   # convection-permitting: no cumulus scheme
                for k in _CUMULUS_ONLY:                # (ArWen refuses these without the scheme that reads them)
                    sw.pop(k, None)
            if sw.get("sf_sfclay_physics"):
                sw.update(isfflx=1, tke_drag_coefficient=0.0, tke_heat_flux=0.0)
            if ph.les:
                # no PBL scheme: the TKE closure mixes the column, fed by the surface layer's fluxes.  MYJ's Eta
                # surface layer needs the MYJ PBL's TKE (revised MM5 instead); the HRRR suite's aerosol PBL
                # mixing needs a PBL scheme
                sw.update(bl_pbl_physics=0, km_opt=2, diff_opt=2)
                if sw.get("sf_sfclay_physics") == 2:
                    sw["sf_sfclay_physics"] = 1
                if sw.get("scalar_pblmix"):
                    sw["scalar_pblmix"] = 0
            cfg = dataclasses.replace(cfg, **sw)
        if self.terrain is not None and bc == "specified":
            cfg = dataclasses.replace(cfg, terrain_opt=1)        # 3-D base state (the reference column stays flat)
        return validate_run_config(cfg)

    def _eclipse_near(self) -> bool:
        """Whether a solar eclipse falls between the run's start and ECLIPSE_DAYS past its time now.  gpuwm looks
        for one until run_seconds (1e9 s here, 32 years), so every run carried its dimming, 20 GPU launches a step."""
        import datetime as _dt
        try:
            from gpuwm.eclipse_windows import eclipses_during
            start = self.start_time or _dt.datetime(2011, 4, 27, 18, tzinfo=_dt.timezone.utc)
            if start.tzinfo is not None:
                start = start.astimezone(_dt.timezone.utc).replace(tzinfo=None)
            ahead = _dt.timedelta(days=ECLIPSE_DAYS, seconds=max(0.0, float(getattr(self, "clock", 0.0) or 0.0)))
            return bool(eclipses_during(start, start + ahead))
        except Exception:                            # noqa: BLE001 - when in doubt, as gpuwm does it
            return True

    def surface_temperature(self) -> float:
        return float(self.theta_f(np.array([0.0]))[0] * (float(self.sounding.psfc) / P0) ** KAPPA)

    def needs_driver(self, cfg) -> bool:
        """gpuwm's persistent physics driver is needed by a suite's PBL / surface /
        radiation, by WDM6 and NSSL (they keep state in it), and by Thompson
        aerosol-aware, its graupel / hail form and TEMPO (it initializes their aerosols)."""
        from gpuwm.core.physics_inventory import physics_enabled
        return bool(physics_enabled(cfg) or int(cfg.mp_physics) in (16, 18, 28, 38, 900))

    def _thermal_inertia(self, lat) -> float:
        """What the five-layer slab soil keeps its heat by (THERIN / 100 of WRF's LANDUSE.TBL), for the run's land and season, by landuse_init's rule."""
        from gpuwm.core.landuse import LANDUSE_COLUMNS, load_landuse_table
        table = load_landuse_table()
        day = self.start_time.timetuple().tm_yday if self.start_time else 117
        winter = (day < 105 or day > 288) != (float(np.mean(lat)) < 0)
        row = table.values[min(2 if winter else 1, table.luseas) - 1, int(self.physics.landuse) - 1]
        return float(np.float32(row[LANDUSE_COLUMNS.index("thermal_inertia")]) / np.float32(100.0))

    def attach_physics(self, s, cfg, rect=None) -> None:
        """gpuwm's physics driver for a state: uniform land (the sounding's surface
        temperature, the configured soil and vegetation), radiation at the run's
        time and place."""
        from gpuwm.core.physics import initialize_physics
        from gpuwm.physics_compat import DECLARED_CONSTANT_GLW_WM2
        ph = self.physics
        ny, nx = cfg.ny, cfg.nx
        if rect is not None and self.latlon is not None:
            X, Y = self.ground_xy(rect)
            lat, lon = self.latlon(X, Y)
        else:
            lat, lon = np.full((ny, nx), ph.latitude), np.full((ny, nx), self.longitude)
        import datetime as _dt
        t0 = self.surface_temperature()
        kw = dict(landmask=1.0, tsk=t0, soil_temperature=t0 - 2.0, soil_moisture=ph.soil_moisture,
                  ivgtyp=ph.landuse, isltyp=ph.soil_type, vegfra=ph.vegetation, tmn=t0 - 6.0)
        if cfg.sf_surface_physics == 1:
            kw["thermal_inertia"] = self._thermal_inertia(lat)
        if not cfg.ra_lw_physics:
            kw["glw"] = DECLARED_CONSTANT_GLW_WM2
        if cfg.ra_lw_physics or cfg.ra_sw_physics:
            start = self.start_time or _dt.datetime(2011, 4, 27, 18, tzinfo=_dt.timezone.utc)
            kw.update(radiation_start_time=start, radiation_latitude=np.asarray(lat, dtype=np.float64),
                      radiation_longitude=np.asarray(lon, dtype=np.float64))
            if cfg.sf_surface_physics == 4:
                kw.update(noahmp_start_time=start, noahmp_latitude=np.asarray(lat, dtype=np.float64),
                          noahmp_longitude=np.asarray(lon, dtype=np.float64))
        from . import aerosols
        aerosols.start(s, lat, lon, (self.start_time or _dt.datetime(2011, 4, 27, 18)).strftime("%Y-%m-%d"), float(cfg.dx))
        drv = initialize_physics(s, cfg, **kw)
        aerosols.keep_edges(s)
        if getattr(s, "physics", None) is None:
            s.physics = drv
        if SKIP_UNREAD:
            # its running totals of radiation and surface energy (WRF history output): read by nothing here
            for n in ("accumulate_radiation_boundary_fluxes", "accumulate_surface_energy"):
                if hasattr(s.physics, n):
                    setattr(s.physics, n, _no_total)

    def drag_coefficient(self, z0):
        """Neutral bulk drag coefficient of the lowest level over roughness z0 (m): (k / ln(z1 / z0))^2."""
        z1 = float(self.z_h[0])
        return (0.4 / np.log(np.maximum(z1 / np.maximum(z0, 1.0e-5), 1.5))) ** 2

    # ----------------------------------------------------------- states
    LBC_INTERVAL = 900.0      # s between boundary-table times when air masses move
    LBC_SPAN = 3600.0         # s of boundary tables attached at once (the engine renews them) -- without a state to
                              # keep its frames (lateral_boundaries' ``state``)
    LBC_AHEAD = 2             # with one: intervals attached at once -- enough to reach past the engine's renewal
                              # margin (Engine.opt.lbc_renew_margin, 300 s), each renewal then adding the one new frame

    def ground_xy(self, rect, sx: int = 0, sy: int = 0, t: float | None = None):
        """Ground coordinates (m) of a patch's mass points (sx = sy = 0) or of
        its u (sx = 1) / v (sy = 1) faces at time t (the grid may be moving)."""
        t = self.clock if t is None else t
        dx = self.grid.dx
        ox, oy = self.offset_at(t)
        x = (rect.i0 + np.arange(rect.nx + sx) + (0.0 if sx else 0.5)) * dx + ox
        y = (rect.j0 + np.arange(rect.ny + sy) + (0.0 if sy else 0.5)) * dx + oy
        return np.meshgrid(x, y)

    # ----------------------------------------------------------- grid motion
    def offset_at(self, t: float):
        """Ground position (m) of the grid origin at model time t."""
        seg = self._track[0]
        for s in self._track:
            if s[0] <= t:
                seg = s
        ts, x0, y0, mx, my = seg
        return x0 + mx * (t - ts), y0 + my * (t - ts)

    def set_motion(self, t: float, motion) -> tuple:
        """Move the grid with ``motion`` (m/s) from model time t on.  Returns the
        change, which every grid-relative wind must lose (a Galilean shift)."""
        x0, y0 = self.offset_at(t)
        new = (float(motion[0]), float(motion[1]))
        d = (new[0] - self.motion[0], new[1] - self.motion[1])
        self._track = [s for s in self._track if s[0] < t] + [(float(t), x0, y0, new[0], new[1])]
        self._apply_motion(new)
        return d

    def truncate_motion(self, t: float) -> tuple:
        """Forget grid-motion changes after model time t (a rollback); returns the
        change of motion back to the motion at t."""
        keep = [s for s in self._track if s[0] <= t] or self._track[:1]
        self._track = keep
        new = (keep[-1][3], keep[-1][4])
        d = (new[0] - self.motion[0], new[1] - self.motion[1])
        self._apply_motion(new)
        return d

    def _apply_motion(self, new) -> None:
        self.motion = new
        self.u_env = self.u_ground - new[0]
        self.v_env = self.v_ground - new[1]
        self.own_drag = bool(self.cd > 0)
        cache = self.__dict__.get("_dev_cache")
        if cache:
            cache.pop("u_env", None)
            cache.pop("v_env", None)
        self._bsnap = None                    # the boundary tables carry the grid-relative winds

    def _column_php(self, th, qv, mup, xp, base=None):
        """gpuwm's moist balanced column (init_moist_balanced) with dry-mass
        perturbation ``mup``: perturbation geopotential (nz+1, ...).  ``base``: a
        terrain base state of these columns (patch_base), else the flat one."""
        from gpuwm.core import constants as c
        co, b = self.coord, base if base is not None else self.base
        nz = self.grid.nz
        terrain = np.ndim(b.mub) > 0
        mub = xp.asarray(np.asarray(b.mub, dtype=np.float64)) if terrain else float(b.mub)
        c1f, c2f, c1h, c2h = co.c1f, co.c2f, co.c1h, co.c2h
        shape = (-1,) + (1,) * (th.ndim - 1)
        lv = lambda a: xp.asarray(np.asarray(a, dtype=np.float64)).reshape(shape)    # a level array, broadcast
        p = xp.empty_like(th)
        q1 = qv[nz - 1]
        q2 = 1.0 / (1.0 + q1)
        q1 = q1 * q2
        p[nz - 1] = -0.5 * (c1f[nz] * mup + q1 * (c1f[nz] * mub + c2f[nz])) / co.rdnw[nz - 1] / q2
        # downward from the top, p[kk] = p[kk + 1] - t[kk]: every level at once (a reversed running sum; the
        # level-by-level loop it replaces cost ~100 small GPU launches a column set, ~0.5 s a re-placed patch)
        qm = 0.5 * (qv[:-1] + qv[1:])
        q2 = 1.0 / (1.0 + qm)
        q1 = qm * q2
        c1w, c2w = lv(c1f[1:nz]), lv(c2f[1:nz])
        t = (c1w * mup + q1 * (c1w * mub + c2w)) / q2 / lv(co.rdn[1:nz])
        p[:nz - 1] = p[nz - 1] - xp.cumsum(t[::-1], axis=0)[::-1]
        if terrain:
            pb = xp.asarray(np.asarray(b.pb, dtype=np.float64))
            alb = xp.asarray(np.asarray(b.alb, dtype=np.float64))
        else:
            pb = xp.asarray(np.asarray(b.pb, dtype=np.float64)).reshape(shape)
            alb = np.asarray(b.alb, dtype=np.float64)
        alt = (c.RD / c.P0) * th * (1.0 + c.RVOVRD * qv) * ((p + pb) / c.P0) ** (-c.CV / c.CP)
        albv = alb if terrain else xp.asarray(alb).reshape(shape)
        al = alt - albv
        php = xp.zeros((nz + 1,) + th.shape[1:], dtype=th.dtype)
        # upward, php[k + 1] = php[k] - dnw[k] (...): a running sum over the levels
        ch, c2 = lv(c1h[:nz]), lv(c2h[:nz])
        u = lv(co.dnw[:nz]) * (((ch * mub + c2) + ch * mup) * al + (ch * mup) * albv)
        php[1:] = -xp.cumsum(u, axis=0)
        return php

    def balance(self, thp, qv, base=None):
        """Hydrostatic columns for theta' and qv on the eta levels (nz, ...):
        the dry-mass perturbation mu' that keeps the model-top geopotential at
        the environment's -- so pressure above an air mass is undisturbed and a
        cold air mass sits under a surface high -- and the perturbation
        geopotential.  ``base``: the columns' terrain base state (patch_base):
        their top then sits where the flat environment column's does.
        Returns (mup, php)."""
        from .boundaries import _xp
        xp = _xp(thp)
        if base is not None:
            thb = xp.asarray(np.asarray(base.thb, dtype=np.float64))
        else:
            thb = xp.asarray(np.asarray(self.base.thb, dtype=np.float64)).reshape((-1,) + (1,) * (thp.ndim - 1))
        th = thb + thp
        if getattr(self, "_php_top_env", None) is None:
            th0 = np.asarray(self.base.thb, dtype=np.float64)[:, None]
            q0 = self.qv_f(self.z_h)[:, None]
            self._php_top_env = float(self._column_php(th0, q0, np.zeros(1), np)[-1, 0])
        target = self._php_top_env
        if base is not None:
            target = target + float(np.asarray(self.base.phb)[-1]) - xp.asarray(np.asarray(base.lid, np.float64))
        mup = xp.zeros(thp.shape[1:], dtype=xp.float64)
        r0 = self._column_php(th, qv, mup, xp, base)[-1] - target
        d = 100.0
        slope = (self._column_php(th, qv, mup + d, xp, base)[-1] - target - r0) / d
        mup = -r0 / slope
        for _ in range(2):
            php = self._column_php(th, qv, mup, xp, base)
            mup = mup - (php[-1] - target) / slope
        php = self._column_php(th, qv, mup, xp, base)
        return mup, php

    # ----------------------------------------------------------- terrain
    def patch_base(self, X, Y):
        """gpuwm terrain base state of columns at ground points (X, Y) (2-D).  Where the sounding's lowest layer lies
        on the ground (follow), its theta is in the base state, at the pressure the sounding has at each height:
        theta' stays the storms' own (cold pools, tornado and activity tests), and the environment stays at rest
        in balance, as the uniform one does."""
        from gpuwm.core import constants as c
        from gpuwm.core.grid import make_base_state
        h = self.terrain.height(X, Y)
        base = make_base_state(self.coord, self.theta_f, p_surf=float(self.sounding.psfc), ztop=self.grid.ztop,
                               terrain_z=h)
        broad = self.broad_ground(X, Y)
        base.lid = base.phb[-1].copy()                       # what balance levels the columns' tops with
        if np.any(broad > 0.0):
            co = self.coord
            z = np.interp(base.pb, self._p_fine[::-1], self._z_fine[::-1])
            zs, dth, _ = self.follow(z, broad)
            base.thb = self.theta_f(zs) + dth
            base.alb = c.RD * base.thb * (base.pb / c.P0) ** c.RCP / base.pb
            for k in range(self.grid.nz):
                base.phb[k + 1] = base.phb[k] - co.dnw[k] * (co.c1h[k] * base.mub + co.c2h[k]) * base.alb[k]
        return base

    FOLLOW_DEPTH = 1500.0        # m above the broad ground where the air is the sounding's at its height again ...
    FOLLOW_STRETCH = 2.5         # ... and at least this many times the ground's height, so the layer squeezed into it
                                 # keeps lapse rates and shears within 1 + 1 / 2.5 of the sounding's
    FOLLOW_DZ, FOLLOW_DH = 25.0, 50.0        # m: the steps of follow's table

    def broad_ground(self, X, Y):
        """Height (m above the model's zero) the sounding's lowest layer lies at (terrain.broad), 0 if nowhere."""
        f = getattr(self.terrain, "broad", None)
        return np.zeros(np.shape(X)) if f is None else np.asarray(f(X, Y), np.float64)

    def follow_height(self, z, broad):
        """The height in the sounding of the air at height z over broad ground ``broad`` (both m above the model's
        zero): its surface at the ground, z itself from the layer's top up."""
        a = np.maximum(np.asarray(z, np.float64) - broad, 0.0)
        depth = np.maximum(self.FOLLOW_DEPTH, self.FOLLOW_STRETCH * np.asarray(broad, np.float64))
        return a + broad * np.minimum(a / depth, 1.0)

    def follow(self, z, broad):
        """The sounding's lowest layer laid on the ground: (height in the sounding its wind and theta are from, K to
        add to that theta, factor on the vapour at z itself) of the air at height z over broad ground ``broad``.  The
        air has the sounding's temperature, not its theta (high plains are about as warm as low ones in the
        afternoon), but no lapse rate steeper than the dry adiabat that the sounding does not have itself.  Its
        vapour stays that of its height above sea level: a moist layer ends where the ground rises out of it (the
        dryline), and laid on the high plains it gave them 6000-9000 J/kg.  Only air made cooler is dried, so as
        not to be brought to saturation."""
        broad = np.asarray(broad, np.float64)
        zs = self.follow_height(z, broad)
        if not np.any(broad > 0.0):
            return zs, np.zeros_like(zs), np.ones_like(zs)
        from scipy.ndimage import map_coordinates
        top = float(np.max(broad))
        if self._follow_table is None or self._follow_table[0] < top:
            self._follow_table = self._make_follow_table(top)
        _, dth, fq = self._follow_table
        at = [np.broadcast_to(np.asarray(z, np.float64) / self.FOLLOW_DZ, zs.shape),
              np.broadcast_to(broad / self.FOLLOW_DH, zs.shape)]
        return zs, *(map_coordinates(a, at, order=1, mode="nearest") for a in (dth, fq))

    def _make_follow_table(self, top: float):
        """(greatest broad ground, theta to add, vapour factor), the two by height and broad ground."""
        n = int(math.ceil(top / self.FOLLOW_DH)) + 1
        H = np.arange(n + 1) * self.FOLLOW_DH
        z = np.arange(0.0, self.grid.ztop + self.FOLLOW_DZ, self.FOLLOW_DZ)[:, None]
        zs = self.follow_height(z, H[None])
        pi = lambda h: (np.interp(h, self._z_fine, self._p_fine) / P0) ** KAPPA
        least_above = lambda a: np.minimum.accumulate(a[::-1], axis=0)[::-1]
        fine = np.arange(0.0, self.grid.ztop + 1.0)
        th = self.theta_f(fine)
        own = np.interp(zs, fine, th - least_above(th))      # K: how superadiabatic the sounding is itself
        th0 = self.theta_f(zs)
        out = least_above(th0 * pi(zs) / pi(z) - own) + own
        p = P0 * pi(z) ** (1.0 / KAPPA)
        q = np.maximum(self.qv_f(z), 1e-9)
        rh = q / qv_sat(p, self.theta_f(z) * pi(z))
        most = np.maximum(rh, 0.95) * qv_sat(p, out * pi(z))
        out[:, 0], fq = th0[:, 0], np.minimum(most / q, 1.0)
        fq[:, 0] = 1.0
        return float(H[-2]), out - th0, fq

    def face_heights(self, X, Y):
        """Heights (nz, ...) of the half levels at ground points over the terrain, above the model's zero: the
        sigma levels squeezed over the ground (for the winds at faces)."""
        h = self.terrain.height(X, Y)
        zt = self.grid.ztop
        return h[None] + self.z_h.reshape((-1,) + (1,) * h.ndim) * (1.0 - h[None] / zt)

    def _env_at(self, prof, z):
        """A level profile of the flat environment (on z_h) at heights z (any shape)."""
        return np.interp(np.asarray(z, np.float64), self.z_h, np.asarray(prof, np.float64))

    def terrain_columns(self, X, Y, t: float):
        """The environment (+ air masses at time t, + large-scale ascent) in columns at ground points over the
        terrain (host, float64): (base, thp, qv, mup, php).  The atmosphere is the sounding's at each height, its
        lowest layer on the ground (follow); the air masses' depths are above the column's own ground (their profiles on the sigma levels)."""
        from gpuwm.core.constants import G as G_
        base = self.patch_base(X, Y)
        phb = np.asarray(base.phb, np.float64)
        zh = 0.5 * (phb[:-1] + phb[1:]) / G_
        _, _, fq = self.follow(zh, self.broad_ground(X, Y))
        qv0 = getattr(self, "qv_env_h", None)
        qv = (self._env_at(qv0, zh) if qv0 is not None else self.qv_f(zh)) * fq
        thp = np.zeros_like(zh)
        if self.airmass:
            m = self.airmass.maps(X, Y, t)
            thp_am, qfac, _, _ = self.airmass.fields_3d(m, self.z_h)
            thp = thp + thp_am
            qv = qv * qfac
            pk = self._pockets(X, Y)
            if pk is not None:
                thp = thp + pk[0]
                qv = qv * pk[1]
        dth = getattr(self, "ls_dth", None)
        if dth is not None and np.any(dth):              # large-scale ascent so far (largescale.py)
            thp = thp + np.asarray(dth)[:, None, None]
            qv = np.maximum(qv + np.asarray(self.ls_dqv)[:, None, None], 1e-7)
        mup, php = self.balance(thp, qv, base)
        return base, thp, qv, mup, php

    def terrain_wind(self, X, Y, t: float, which: str):
        """u or v (nz, ...) of the environment (+ air masses) at ground points (faces) over the terrain."""
        z = self.follow_height(self.face_heights(X, Y), self.broad_ground(X, Y))
        w = self._env_at(self.u_env if which == "u" else self.v_env, z)
        if self.airmass:
            w = w + self.airmass_wind(X, Y, t, which)
        return w

    TERRAIN_STRIDE = 2           # rim / keep targets of terrain patches every this many cells

    def terrain_targets(self, rect, t: float) -> dict:
        """Rim (and air-mass keep) targets of a patch over the terrain -- or on flat ground with sounding pockets,
        whose columns the air-mass maps cannot describe -- in the synoptic-target layout (forcing._apply_synoptic):
        u, v, theta', qv (nz, cy, cx) at every TERRAIN_STRIDE-th cell centre."""
        import cupy as cp
        s = self.TERRAIN_STRIDE
        cx, cy = max(1, -(-rect.nx // s)), max(1, -(-rect.ny // s))
        ox, oy = self.offset_at(t)
        dx = self.grid.dx
        x = (rect.i0 + (np.arange(cx) + 0.5) * s) * dx + ox
        y = (rect.j0 + (np.arange(cy) + 0.5) * s) * dx + oy
        X, Y = np.meshgrid(x, y)
        if self.terrain is not None:
            _, thp, qv, _, _ = self.terrain_columns(X, Y, t)
            out = {"thp": thp, "qv": qv, "u": self.terrain_wind(X, Y, t, "u"), "v": self.terrain_wind(X, Y, t, "v")}
        else:
            thp, qv, _, _ = self.airmass_columns(X, Y, t)
            out = {"thp": thp, "qv": qv, "u": self.u_env[:, None, None] + self.airmass_wind(X, Y, t, "u"),
                   "v": self.v_env[:, None, None] + self.airmass_wind(X, Y, t, "v")}
        maps = {k: cp.asarray(v, dtype=cp.float32) for k, v in out.items()}
        maps.update(cy=cy, cx=cx, stride=float(s),
                    # the lowest layer on the ground is held too: carried up a slope, it would cool all run long
                    keep=bool(self.airmass) or bool(getattr(self.terrain, "follow", False)))
        if self.airmass and not getattr(self.airmass, "synoptic", False):
            # the boundaries' keep as on flat ground: kept air masses, the backed winds ahead of them and
            # the frontal zones' hold (forcing.relax_target3d), not only the edge rim; and the sounding pockets'
            # gentle hold (pockets.keep_maps), deeper
            m = self.airmass.maps(X, Y, t)
            pk = getattr(self.airmass, "pockets", None)
            if pk is not None:
                from .pockets import keep_maps
                kt, kw, kh = keep_maps(pk, X, Y)
                for h, w, k in (("H", "nudge", kt), ("Hq", "nudge", kt), ("Hw", "wnudge", kw)):
                    m[h] = np.where(k > m[w], kh, m[h])
                m["nudge"] = np.maximum(m["nudge"], kt)
                m["wnudge"] = np.maximum(m["wnudge"], kw)
            if np.any(m["nudge"] > 0) or np.any(m["wnudge"] > 0):
                g = {k: cp.asarray(m[k], dtype=cp.float32)
                     for k in ("nudge", "wnudge", "H", "Hq", "Hw", "hold", "pin", "pin_lo")}
                pin = (g["pin"], g["pin_lo"]) if np.any(m["pin"] > 0) else (None, None)
                maps["am"] = {"thp": (g["nudge"], g["H"], g["hold"]) + pin,
                              "qv": (g["nudge"], g["Hq"], g["hold"], None, None),
                              "u": (g["wnudge"], g["Hw"], None, None, None),
                              "v": (g["wnudge"], g["Hw"], None, None, None)}
        return maps

    def _lifted(self, s) -> None:
        """A new state in the environment as large-scale ascent has changed it so far (largescale.py): its
        theta' and qv offsets, the column re-balanced (mu', phi')."""
        dth = getattr(self, "ls_dth", None)
        if dth is None or not np.any(dth):
            return
        import cupy as cp
        from gpuwm.core.diagnostics import update_diagnostics
        from gpuwm.core.state import DTYPE
        qv0 = np.asarray(getattr(self, "qv_env_h", self.qv_f(self.z_h)), dtype=np.float64)
        th = cp.asarray(np.asarray(dth, dtype=np.float64))[:, None]
        qv = cp.asarray(np.maximum(qv0 + self.ls_dqv, 1e-7))[:, None]
        mup, php = self.balance(th, qv)
        s.thp[...] = th[:, :, None].astype(DTYPE)
        s.qv[...] = qv[:, :, None].astype(DTYPE)
        s.php[...] = php[:, :, None].astype(DTYPE)
        s.mup[...] = DTYPE(float(mup[0]))
        update_diagnostics(s)

    def airmass_columns(self, X, Y, t: float, xp=np):
        """theta', qv (nz, ...), mu' and phi' of the air masses at ground points (X, Y)."""
        m = self.airmass.maps(X, Y, t)
        if xp is not np:
            m = self.airmass.to_device(m)
        thp, qfac, _, _ = self.airmass.fields_3d(m, self.z_h)
        qv_env = xp.asarray(self.qv_f(self.z_h)).reshape((-1,) + (1,) * (thp.ndim - 1))
        qv = qv_env * qfac
        pk = self._pockets(X, Y, xp)
        if pk is not None:
            thp = thp + pk[0]
            qv = qv * pk[1]
        dth = getattr(self, "ls_dth", None)
        if dth is not None and np.any(dth):              # large-scale ascent so far (largescale.py)
            shape = (-1,) + (1,) * (thp.ndim - 1)
            thp = thp + xp.asarray(dth).reshape(shape)
            qv = xp.maximum(qv + xp.asarray(self.ls_dqv).reshape(shape), 1e-7)
        mup, php = self.balance(thp, qv)
        return thp, qv, mup, php

    def airmass_wind(self, X, Y, t: float, which: str, xp=np):
        """Air-mass wind anomaly (du or dv, (nz, ...)) at ground points (X, Y)."""
        m = self.airmass.maps(X, Y, t)
        if xp is not np:
            m = self.airmass.to_device(m)
        _, _, du, dv = self.airmass.fields_3d(m, self.z_h)
        pk = self._pockets(X, Y, xp)
        if pk is not None:
            du, dv = du + pk[2], dv + pk[3]
        return du if which == "u" else dv

    def _pockets(self, X, Y, xp=np, levels=None):
        """The sounding pockets' (theta' added, vapour factor, du, dv) at ground points, or None."""
        pk = getattr(self.airmass, "pockets", None) if self.airmass else None
        return pk.fields(X, Y, xp, levels) if pk is not None else None

    def _uncovered(self, rect, keep, sx: int = 0, sy: int = 0):
        """Bool (ny + sy, nx + sx) of a patch's points at ``rect`` (mass points, or u / v faces) that no rect of
        ``keep`` covers -- what patch._copy_carried does not fill from them (faces on a kept rect's far edge
        included, as it copies them) -- or None when nothing is kept."""
        if not keep:
            return None
        m = np.ones((rect.ny + sy, rect.nx + sx), bool)
        for k in keep:
            i0, i1 = max(k.i0, rect.i0) - rect.i0, min(k.i1, rect.i1) - rect.i0 + (1 if sx else 0)
            j0, j1 = max(k.j0, rect.j0) - rect.j0, min(k.j1, rect.j1) - rect.j0 + (1 if sy else 0)
            if i1 > i0 and j1 > j0:
                m[j0:j1, i0:i1] = False
        return m

    def new_state(self, cfg, rect=None, keep=None):
        """A gpuwm state for ``cfg``: the environment, plus the air masses of the
        run's boundaries when ``rect`` places it on the world (built with
        gpuwm's own balanced-column construction).  A specified-boundary config
        gets the matching lateral boundary forcing.  ``keep``: rects (world cells) whose
        contents will be copied over it straight after (a re-fit's old patch, a merge's
        or a split's): the air masses' columns and winds are worked out only where they
        are not -- the newly covered strip -- the rest left at the base state until the
        copy (it was all worked out and then overwritten: ~0.5 s of a dryline patch's
        re-fit).  Not with terrain (its per-column base state is not copied)."""
        import cupy as cp
        from gpuwm.core.state import DTYPE
        from .profiler import PROF
        times, t_mark = {}, [time.perf_counter()]

        def mark(name):                       # each stage's time (the re-fit's Log line, the profile)
            try:
                cp.cuda.get_current_stream().synchronize()
            except Exception:                 # noqa: BLE001 - the CPU backend
                pass
            now = time.perf_counter()
            times[name] = times.get(name, 0.0) + now - t_mark[0]
            t_mark[0] = now
            PROF.lap(f"step/building a patch: {name}")

        am = self.airmass if rect is not None else None
        terrain = self.terrain is not None and rect is not None
        if terrain:
            from gpuwm.core.diagnostics import update_diagnostics
            from gpuwm.core.state import init_at_rest
            X, Y = self.ground_xy(rect)
            base, thp, qv, mup, php = self.terrain_columns(X, Y, self.clock)
            s = init_at_rest(cfg, self.coord, base)
            s.thp[...] = cp.asarray(thp, dtype=DTYPE)
            s.qv[...] = cp.asarray(qv, dtype=DTYPE)
            s.php[...] = cp.asarray(php, dtype=DTYPE)
            s.mup[...] = cp.asarray(mup, dtype=DTYPE)
            del base, thp, qv, php
            update_diagnostics(s)
            for name, sx, sy in (("u", 1, 0), ("v", 0, 1)):
                Xf, Yf = self.ground_xy(rect, sx, sy)
                getattr(s, name)[...] = cp.asarray(self.terrain_wind(Xf, Yf, self.clock, name), dtype=DTYPE)
        elif am and STRIP_AIR and self._uncovered(rect, keep) is not None:
            # only the newly covered points, as one row of columns, put in their places
            from gpuwm.core.diagnostics import update_diagnostics
            from gpuwm.core.state import init_at_rest
            s = init_at_rest(cfg, self.coord, self.base)
            X, Y = self.ground_xy(rect)
            jj, ii = np.nonzero(self._uncovered(rect, keep))
            if len(jj):
                thp, qv, mup, php = self.airmass_columns(X[jj, ii][None], Y[jj, ii][None], self.clock, xp=cp)
                dj, di = cp.asarray(jj), cp.asarray(ii)
                s.thp[:, dj, di] = thp[:, 0, :].astype(DTYPE)
                s.qv[:, dj, di] = qv[:, 0, :].astype(DTYPE)
                s.php[:, dj, di] = php[:, 0, :].astype(DTYPE)
                s.mup[dj, di] = mup[0].astype(DTYPE)
                del thp, qv, php
            update_diagnostics(s)
            for name, sx, sy, env in (("u", 1, 0, self.u_env), ("v", 0, 1, self.v_env)):
                Xf, Yf = self.ground_xy(rect, sx, sy)
                fj, fi = np.nonzero(self._uncovered(rect, keep, sx, sy))
                a = getattr(s, name)
                a[...] = cp.asarray(env, dtype=DTYPE)[:, None, None]
                if len(fj):
                    d = self.airmass_wind(Xf[fj, fi][None], Yf[fj, fi][None], self.clock, name, xp=cp)
                    a[:, cp.asarray(fj), cp.asarray(fi)] = (cp.asarray(env)[:, None] + d[:, 0, :]).astype(DTYPE)
        elif am:
            from gpuwm.core.diagnostics import update_diagnostics
            from gpuwm.core.state import init_at_rest
            s = init_at_rest(cfg, self.coord, self.base)
            X, Y = self.ground_xy(rect)
            thp, qv, mup, php = self.airmass_columns(X, Y, self.clock, xp=cp)
            s.thp[...] = thp.astype(DTYPE)
            s.qv[...] = qv.astype(DTYPE)
            s.php[...] = php.astype(DTYPE)
            s.mup[...] = mup.astype(DTYPE)
            del thp, qv, php
            update_diagnostics(s)
            for name, sx, sy, env in (("u", 1, 0, self.u_env), ("v", 0, 1, self.v_env)):
                Xf, Yf = self.ground_xy(rect, sx, sy)
                d = self.airmass_wind(Xf, Yf, self.clock, name, xp=cp)
                getattr(s, name)[...] = (cp.asarray(env)[:, None, None] + d).astype(DTYPE)
        else:
            from gpuwm.core.moist import init_moist_balanced
            s = init_moist_balanced(cfg, self.coord, self.base, self.qv_f, None)
            s.u[...] = cp.asarray(self.u_env, dtype=DTYPE)[:, None, None]
            s.v[...] = cp.asarray(self.v_env, dtype=DTYPE)[:, None, None]
            self._lifted(s)
        mark("the air in every column (terrain, air masses or the sounding) and its winds")
        tk = getattr(self, "tke_profile", None)          # the spun-up environment's turbulence (Engine.spin_up)
        if tk is not None and getattr(s, "tke", None) is not None and s.tke.shape[0] == len(tk):
            s.tke[...] = cp.asarray(tk, dtype=s.tke.dtype)[:, None, None]
        if self.f != 0.0:
            s.set_map_coriolis(f=np.full((cfg.ny, cfg.nx), self.f),
                               e=np.zeros((cfg.ny, cfg.nx)))
        mark("turbulence and Coriolis")
        if self.needs_driver(cfg):
            self.attach_physics(s, cfg, rect)
            tpl = getattr(self, "driver_template", None)
            if tpl and rect is not None and getattr(s, "physics", None) is not None:
                # the land surface the suite's reference column has had so far (Engine._follow_reference)
                from .patch import driver_lookup
                for path, a in tpl.items():
                    d = driver_lookup(s, path)
                    if d is not None and d.dtype == a.dtype and d.shape[:-2] == a.shape[:-2]:
                        d[...] = a
        mark("the physics suite's driver and land surface")
        if cfg.specified:
            s.atmo_lbc_end = self.attach_boundaries(s, cfg, rect if (am or terrain) else None)
            mark("lateral boundary tables (from the air masses ahead in time)")
        s._build_times = times
        return s

    def attach_boundaries(self, state, cfg, rect=None, t0: float | None = None) -> float:
        """(Re)attach lateral boundary forcing to a patch state, keeping its
        model time; returns the time the tables run out (inf if never)."""
        from gpuwm.ingest.lateral_bc import attach_lateral_boundaries
        elapsed = float(getattr(state, "elapsed_seconds", 0.0) or 0.0)
        # (a patch's own kept frames only with moving air masses on the world; a nest's environment, FineEnv, has its
        # own lateral_boundaries: 'state' given to it made every nest fail to build, 2026-11-19)
        if rect is not None and self.airmass:
            lbc = self.lateral_boundaries(cfg.nx, cfg.ny, rect=rect, t0=t0, state=state)
        else:
            lbc = self.lateral_boundaries(cfg.nx, cfg.ny, rect=rect, t0=t0)
        attach_lateral_boundaries(state, lbc)
        state.elapsed_seconds = elapsed
        end = lbc.intervals[-1].end_seconds
        return math.inf if end >= 1.0e8 else end

    def _boundary_snapshot(self):
        """Coupled boundary fields of one undisturbed column (host, float64)."""
        if getattr(self, "_bsnap", None) is None:
            from gpuwm.ingest.lateral_bc import domain_boundary_snapshot
            n = 16
            cfg = self.run_config(n, n, bc="periodic")
            small = self.new_state(cfg)
            snap = {}
            for name, a in domain_boundary_snapshot(small).items():
                a = np.asarray(a, dtype=np.float64)
                if a.ndim == 2:
                    a = a[None]
                sy, sx = a.shape[-2] - n, a.shape[-1] - n
                snap[name] = (a[:, n // 2, n // 2].copy(), sy, sx)
            # the boundary scalar inventory of a specified patch
            pcfg = self.run_config(32, 32, bc="specified")
            from gpuwm.boundary_fields import external_scalar_fields
            want = set(snap) - {"qv"} | set(external_scalar_fields(pcfg))
            missing = want - set(snap)
            if missing:
                raise RuntimeError(f"no environment boundary values for {sorted(missing)}")
            self._bsnap = {k: v for k, v in snap.items() if k in want}
            del small
        return self._bsnap

    def lateral_boundaries(self, nx: int, ny: int, width: int = 5, rect=None, t0: float | None = None, state=None):
        """WRF specified/relaxation forcing.  Without air masses (or without a
        place on the world) it is the environment, constant in time; with them
        it is the moving air masses along the patch edges, linear in time
        between tables every LBC_INTERVAL s from ``t0`` (default: now) for LBC_SPAN s."""
        from gpuwm.ingest.lateral_bc import (LateralBoundaries,
                                             build_lateral_interval_from_sides)
        if self.terrain is not None and rect is not None and not self.airmass:
            sides = self.airmass_sides(rect, width, self.clock)     # each column over its own ground
            interval = build_lateral_interval_from_sides(sides, sides, start_seconds=0.0, end_seconds=1.0e9)
            return LateralBoundaries((interval,), width, 1, 4)
        if not (self.airmass and rect is not None):
            sides = {"west": {}, "east": {}, "south": {}, "north": {}}
            for name, (col, sy, sx) in self._boundary_snapshot().items():
                nk = col.shape[0]
                c = col[:, None, None]
                we = np.ascontiguousarray(np.broadcast_to(c, (nk, ny + sy, width)))
                sn = np.ascontiguousarray(np.broadcast_to(c, (nk, width, nx + sx)))
                sides["west"][name] = we
                sides["east"][name] = we
                sides["south"][name] = sn
                sides["north"][name] = sn
            interval = build_lateral_interval_from_sides(sides, sides, start_seconds=0.0,
                                                         end_seconds=1.0e9)
            return LateralBoundaries((interval,), width, 1, 4)
        t0 = self.clock if t0 is None else float(t0)
        if state is not None:
            # a patch's own frames: from the time it was built, every LBC_INTERVAL, the first LBC_AHEAD intervals
            # now and one more frame at each renewal, the ones it has kept (the edges' air masses at a frame time are
            # the same whenever they are asked for).  A new patch (a re-fit, a merge, a split) built every frame of
            # the hour ahead and most were thrown away at its next re-fit, minutes later: ~1 s of a ~1.6 s re-fit
            # of a dryline patch on an RTX 3060.  The tables are the same as before up to its first renewal
            cache = getattr(state, "_lbc_frames", None)
            if cache is None or cache["rect"] != rect or cache["width"] != width:
                cache = {"rect": rect, "width": width, "anchor": t0, "frames": {}}
            k = max(0, int(math.floor((t0 - cache["anchor"]) / self.LBC_INTERVAL + 1e-9)))
            times = [cache["anchor"] + (k + q) * self.LBC_INTERVAL for q in range(self.LBC_AHEAD + 1)]
            frames = []
            for t in times:
                key = round(t, 6)
                f = cache["frames"].get(key)
                if f is None:
                    f = self.airmass_sides(rect, width, t)
                frames.append((key, f))
            cache["frames"] = dict(frames)
            state._lbc_frames = cache
            frames = [f for _, f in frames]
            intervals = tuple(build_lateral_interval_from_sides(
                frames[q], frames[q + 1], start_seconds=times[q], end_seconds=times[q + 1])
                for q in range(len(times) - 1))
            return LateralBoundaries(intervals, width, 1, 4)
        n = max(1, int(round(self.LBC_SPAN / self.LBC_INTERVAL)))
        times = [t0 + k * self.LBC_INTERVAL for k in range(n + 1)]
        frames = [self.airmass_sides(rect, width, t) for t in times]
        intervals = tuple(build_lateral_interval_from_sides(
            frames[k], frames[k + 1], start_seconds=times[k], end_seconds=times[k + 1]) for k in range(n))
        return LateralBoundaries(intervals, width, 1, 4)

    def airmass_sides(self, rect, width: int, t: float) -> dict:
        """W/E/S/N boundary strips (coupled, like domain_boundary_snapshot +
        extract_lateral_side) of the environment + air masses at time t."""
        from gpuwm.ingest.lateral_bc import extract_lateral_side
        NX, NY = rect.nx, rect.ny
        w = width
        regions = {"west": (0, w, 0, NY), "east": (NX - w, NX, 0, NY),
                   "south": (0, NX, 0, w), "north": (0, NX, NY - w, NY)}
        if BATCH_SIDES and self.terrain is None:
            # the four sides' air masses in one call each (columns, u faces, v faces) instead of one a side: each call
            # costs about as much again however few its points (its maps are set up afresh) -- a frame's four sides
            # were 12 calls, a new patch's 3 frames 36.  The air masses are worked out point by point, so the values
            # are the same
            regs = list(regions.items())
            got = self._coupled_regions(rect, [reg for _, reg in regs], t)
            return {side: extract_lateral_side(g, side, w) for (side, _), g in zip(regs, got)}
        return {side: extract_lateral_side(self._coupled_region(rect, *reg, t), side, w)
                for side, reg in regions.items()}

    def _coupled_regions(self, rect, regs, t: float) -> list:
        """_coupled_region for several regions of a patch at once: their points' air masses in one call each."""
        from .patch import Rect
        subs = [Rect(rect.i0 + ia, rect.j0 + ja, ib - ia, jb - ja) for ia, ib, ja, jb in regs]

        def batched(fn, grids):
            # (X, Y) grids of the regions -> fn on all their points as one row -> each region's (..., nj, ni)
            shapes = [g[0].shape for g in grids]
            X = np.concatenate([g[0].ravel() for g in grids])[None]
            Y = np.concatenate([g[1].ravel() for g in grids])[None]
            outs = fn(X, Y)
            res, off = [], 0
            for shp in shapes:
                n = shp[0] * shp[1]
                res.append([o[..., 0, off:off + n].reshape(o.shape[:-2] + shp) for o in outs])
                off += n
            return res

        cols = batched(lambda X, Y: self.airmass_columns(X, Y, t), [self.ground_xy(sb, t=t) for sb in subs])
        wu = batched(lambda X, Y: (self.airmass_wind(X, Y, t, "u"),), [self.ground_xy(sb, 1, 0, t=t) for sb in subs])
        wv = batched(lambda X, Y: (self.airmass_wind(X, Y, t, "v"),), [self.ground_xy(sb, 0, 1, t=t) for sb in subs])
        return [self._coupled_from(reg, c, u[0], v[0]) for reg, c, u, v in zip(regs, cols, wu, wv)]

    def _coupled_from(self, reg, cols, du, dv) -> dict:
        """_coupled_region's fields from its air masses already worked out (columns, the u and v faces' winds)."""
        ia, ib, ja, jb = reg
        snap = self._boundary_snapshot()
        co = self.coord
        thp, qv, mup, php = cols
        mu = float(self.base.mub) + mup
        thb = np.asarray(self.base.thb, dtype=np.float64)[:, None, None]
        c1h, c2h = co.c1h[:, None, None], co.c2h[:, None, None]
        c1f, c2f = co.c1f[:, None, None], co.c2f[:, None, None]
        chm = c1h * mu[None] + c2h
        chf = c1f * mu[None] + c2f
        mux = np.empty((mu.shape[0], mu.shape[1] + 1))
        mux[:, 1:-1] = 0.5 * (mu[:, 1:] + mu[:, :-1])
        mux[:, 0] = mu[:, 0]
        mux[:, -1] = mu[:, -1]
        muy = np.empty((mu.shape[0] + 1, mu.shape[1]))
        muy[1:-1] = 0.5 * (mu[1:] + mu[:-1])
        muy[0] = mu[0]
        muy[-1] = mu[-1]
        u = self.u_env[:, None, None] + du
        v = self.v_env[:, None, None] + dv
        out = {
            "u": (c1h * mux[None] + c2h) * u,
            "v": (c1h * muy[None] + c2h) * v,
            "theta": chm * (thb + thp - 300.0),
            "phi": chf * php,
            "mu": mup[None],
            "qv": chm * qv,
        }
        result = {}
        for name, (col, sy, sx) in snap.items():
            if name in out:
                result[name] = out[name]
            else:
                shape = (jb - ja + sy, ib - ia + sx)
                result[name] = np.broadcast_to(col[:, None, None], (col.shape[0],) + shape)
        return result

    def _coupled_region(self, rect, ia: int, ib: int, ja: int, jb: int, t: float) -> dict:
        """Coupled boundary fields (gpuwm.ingest.lateral_bc._coupled_device_fields)
        of mass cells [ja:jb, ia:ib] of a patch at ``rect`` with the air masses
        at time t, with u faces ia..ib and v faces ja..jb."""
        from .patch import Rect
        snap = self._boundary_snapshot()
        co = self.coord
        NX, NY = rect.nx, rect.ny
        sub = Rect(rect.i0 + ia, rect.j0 + ja, ib - ia, jb - ja)
        X, Y = self.ground_xy(sub, t=t)
        if self.terrain is not None:
            base, thp, qv, mup, php = self.terrain_columns(X, Y, t)
            mu = np.asarray(base.mub, np.float64) + mup
            thb = np.asarray(base.thb, np.float64)
        else:
            thp, qv, mup, php = self.airmass_columns(X, Y, t)
            mu = float(self.base.mub) + mup                           # (nj, ni)
            thb = np.asarray(self.base.thb, dtype=np.float64)[:, None, None]
        c1h, c2h = co.c1h[:, None, None], co.c2h[:, None, None]
        c1f, c2f = co.c1f[:, None, None], co.c2f[:, None, None]
        chm = c1h * mu[None] + c2h
        chf = c1f * mu[None] + c2f
        # mass at faces: mean of the two cells, the boundary cell's own at the patch edges
        mux = np.empty((mu.shape[0], mu.shape[1] + 1))
        mux[:, 1:-1] = 0.5 * (mu[:, 1:] + mu[:, :-1])
        mux[:, 0] = mu[:, 0]
        mux[:, -1] = mu[:, -1]
        muy = np.empty((mu.shape[0] + 1, mu.shape[1]))
        muy[1:-1] = 0.5 * (mu[1:] + mu[:-1])
        muy[0] = mu[0]
        muy[-1] = mu[-1]
        Xu, Yu = self.ground_xy(sub, 1, 0, t=t)
        Xv, Yv = self.ground_xy(sub, 0, 1, t=t)
        if self.terrain is not None:
            u = self.terrain_wind(Xu, Yu, t, "u")
            v = self.terrain_wind(Xv, Yv, t, "v")
        else:
            u = self.u_env[:, None, None] + self.airmass_wind(Xu, Yu, t, "u")
            v = self.v_env[:, None, None] + self.airmass_wind(Xv, Yv, t, "v")
        out = {
            "u": (c1h * mux[None] + c2h) * u,
            "v": (c1h * muy[None] + c2h) * v,
            "theta": chm * (thb + thp - 300.0),
            "phi": chf * php,
            "mu": mup[None],
            "qv": chm * qv,
        }
        result = {}
        for name, (col, sy, sx) in snap.items():
            if name in out:
                result[name] = out[name]
            else:                       # anything else (hydrometeors...): the environment's
                shape = (jb - ja + sy, ib - ia + sx)
                result[name] = np.broadcast_to(col[:, None, None], (col.shape[0],) + shape)
        return result

    def describe(self) -> dict:
        g = self.grid
        return {
            "dx": g.dx, "nz": g.nz, "ztop": g.ztop, "dt_max": g.dt,
            "z_w": [round(float(z), 1) for z in self.z_w],
            "lowest_level_m": round(float(self.z_h[0]), 1),
            "cd": round(self.cd, 5), "f": self.f,
            "physics": dataclasses.asdict(self.physics),
            "microphysics": MICROPHYSICS.get(int(self.physics.mp_physics), str(self.physics.mp_physics)),
        }
