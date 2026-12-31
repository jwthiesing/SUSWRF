"""The viewer's tweak to gpuwm's Thompson microphysics: rain evaporation scaled by RAIN_EVAP (the cold-pool fix).

Thompson's rain evaporation (WRF's prv_rev) cooled the storms' outflow too much in the viewer's runs: HP storms
sat in -5..-8 K cold pools within 10 km, and the rear-flank air under tornadoes was colder than observed (Markowski
et al. 2002: -1..-3 K under tornadic RFDs), which starves low-level stretching.  Part of it is the storms' rain area
(heavy-rain cores 2-3x too wide), part the missing surface fluxes that warm a real cold pool back up; scaling the
evaporation is the lever left.  gpuwm passes every CUDA unit through gpuwm.physics_params.edit_kernel_source before
compiling it, and its headers through kernels._extra_header_text: both are wrapped here to multiply the evaporation
rate, after WRF's cap to what the air can take, by RAIN_EVAP -- in all four Thompson variants (mp 8 classic and
fused column, mp 28 aerosol-aware, the WRF 3.9 fork).  The installed runtime is not touched; compiled kernels are
cached by their source, so a scaled build never mixes with a plain one.  Each run sets it when it builds (set_scale;
the Physics tab's Rain evaporation, settings physics.rain_evap); it is process-wide, and a process has one run at a
time.  The environment variable ARHT_RAIN_EVAP overrides them all (tests)."""
from __future__ import annotations

import logging
import math
import os
import re
import sys

log = logging.getLogger(__name__)

RAIN_EVAP = 0.6          # x Thompson's rain evaporation rate (1 = WRF's own)
LEAST, MOST = 0.0, 1.5   # what a run may ask for
THOMPSON = (8, 28, 38)   # the mp_physics it works on

_RULES = (
    # aerosol-aware (thompson_aerosol_sat.cu), classic (thompson_classic.cu), the 3.9 fork (thompson_fork.cu)
    re.compile(r"(prv_rev\s*=\s*(?:fmin|dmin_)\(\s*\(double\)\s*rate_max\s*,\s*prv_rev\s*\*\s*\(double\)\s*orho\s*\))\s*;"),
    # mp 8 per-level kernels (thompson.cu)
    re.compile(r"(evaporation_rate\s*=\s*fmin\(\s*\(double\)\s*maximum_rate\s*,\s*evaporation_rate\s*\*\s*\(double\)\s*orho\s*\))\s*;"),
    # the fused column (thompson_column_generated.cuh)
    re.compile(r"(prv_rev\[0\+\(k-\(kts\)\)\*\(1\)\]\s*=\s*tc_min\(\(\(double\)\(rate_max\)\),\(prv_rev\[0\+\(k-\(kts\)\)\*\(1\)\]\*orho\)\))\s*;"),
)
_DONE = {"installed": False, "scale": 1.0, "edits": {}}


def scale(asked=None) -> float:
    """The scale for a run that asks for ``asked`` (None: the default), within LEAST..MOST."""
    for v in (os.environ.get("ARHT_RAIN_EVAP"), asked):
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(v):
            return min(max(v, LEAST), MOST)
    return RAIN_EVAP


def _edit(name: str, text: str) -> str:
    s = _DONE["scale"]
    if abs(s - 1.0) < 1e-6 or "thompson" not in name and "prv_rev" not in text:
        return text
    n = 0
    for rule in _RULES:
        text, k = rule.subn(lambda m: f"{m.group(1)} * (double){s:.6f};", text)
        n += k
    if n:
        _DONE["edits"][name] = _DONE["edits"].get(name, 0) + n
        log.info("rain evaporation x%.2f in %s (%d sites)", s, name, n)
    return text


def install() -> None:
    """Wrap gpuwm's source hooks (once per process)."""
    if _DONE["installed"]:
        return
    _DONE["installed"] = True
    _DONE["scale"] = scale()
    try:
        import gpuwm.physics_params as pp
        import gpuwm.core.kernels as kk
    except Exception:
        log.exception("rain evaporation tweak: gpuwm not importable")
        return
    orig_edit = pp.edit_kernel_source

    def edit_kernel_source(module, text):
        return _edit(module, orig_edit(module, text))
    pp.edit_kernel_source = edit_kernel_source
    orig_hdr = kk._extra_header_text

    def _extra_header_text(name, kernel_dir=kk._KDIR, *, fast_libm: bool | None = None):
        return _edit(name + " (headers)", orig_hdr(name, kernel_dir))
    kk._extra_header_text = _extra_header_text


def set_scale(asked=None) -> float:
    """The scale for the run about to build (no other may be stepping): Thompson's kernels are made again if it changed."""
    install()
    s = scale(asked)
    if abs(s - _DONE["scale"]) > 1e-6:
        _DONE["scale"] = s
        _DONE["edits"] = {}
        _forget()
    return s


def _forget() -> None:
    """Drop the kernels gpuwm holds in memory (their source is asked for again; those on disk go by their source)."""
    for name, mod in list(sys.modules.items()):
        if mod is None or not (name == "gpuwm.core.kernels" or name.startswith("gpuwm.core.thompson")):
            continue
        for key, held in list(vars(mod).items()):
            if key in ("_MODULES", "_AEROSOL_MODULES", "_FAST_CB_MOD") and isinstance(held, dict):
                held.clear()
            elif (hasattr(held, "cache_clear") and getattr(held, "__module__", "") == name
                  and (name == "gpuwm.core.kernels" or "module" in key.lower() or "kernel" in key.lower())):
                held.cache_clear()
    settled = sys.modules.get("gpuwm.core.settled")
    if settled is not None:
        settled.forget()


def describe(mp=None) -> str:
    """A note for the run's list ("" where nothing is scaled: WRF's own rate, or microphysics other than Thompson)."""
    s = _DONE["scale"]
    if abs(s - 1.0) < 1e-6 or (mp is not None and int(mp) not in THOMPSON):
        return ""
    return f"Thompson rain evaporation x{s:.2f} (" + ("the cold-pool fix)" if abs(s - RAIN_EVAP) < 1e-6 else "set in the Physics tab; 1 = WRF's own)")
