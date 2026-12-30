"""P3 microphysics (mp_physics 50-53) on a Mac: what ArWen's start-up library does, without the library.

ArWen reads P3's lookup tables through a compiled library, ``rw_p3`` (``gpuwm.core.p3_rust``), of which its package has
Windows and Linux builds only, and no source.  It is called once at a run's start, never in a step, and does two things:
it parses WRF's table files, which are in the package, and it integrates the three small rain tables.  ArWen's Python
reference (``gpuwm.core.p3_tables``) does the same, except the three-moment table, which :func:`_three_moment_table` reads.

Every table read is held to ArWen's SHA-256 of the arrays WRF's own Fortran holds.  The package has no such number for the rain
tables; tests/test_p3_mac.py checks those against the integrals in binary64.

A library that is there (built, or named by ``GPUWM_P3_BRIDGE``) is used instead.  Nothing here acts on Windows or Linux.
"""
from __future__ import annotations

import hashlib
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np


def _held(arrays, *pins):
    """``arrays``, when their bytes are the ones WRF's Fortran holds."""
    for a, pin in zip(arrays, pins, strict=True):
        found = hashlib.sha256(b"".join(x.tobytes() for x in a) if isinstance(a, tuple) else a.tobytes()).hexdigest()
        if found != pin:
            raise ValueError(f"a P3 lookup table was not read as WRF reads it (SHA-256 {found}, not {pin})")
    return arrays


@lru_cache(maxsize=4)
def init_two_moment(root: str):
    """(ice, ice-rain collection, vn, vm, revap), as ``p3_rust.init_two_moment``."""
    from gpuwm.core import p3_tables as T
    tables = _held(T.load_lookup_table_1(root), T.FORTRAN_ITAB_SHA256, T.FORTRAN_ITABCOLL_SHA256)
    return (*tables, *T.generate_rain_tables())


def _three_moment_table(root: str):
    """WRF's TRIPLE_MOMENT_ICE read loop: per (mu_i, density, rime fraction) block 50 records of 4 indices and 15 values,
    then 50 x 30 records of 3 indices and 2 values."""
    from gpuwm.core import p3_tables as T
    asset = T.TABLE_1_ASSETS[True]
    blob = T._validate_asset_bytes(Path(root) / asset.filename, asset)     # (version, size and SHA-256 of the text)
    ice, coll = asset.index_tokens + asset.tabsize, 3 + T.COLLTABSIZE
    blocks = (asset.zsize, T.DENSIZE, T.RIMSIZE)
    first = T.ISIZE * ice
    values = np.array(blob.split(b"\n", 1)[1].split(), dtype=np.float64).reshape(*blocks, first + T.ISIZE * T.RCOLLSIZE * coll)
    itab = values[..., :first].reshape(*blocks, T.ISIZE, ice)[..., asset.index_tokens:]
    itabcoll = values[..., first:].reshape(*blocks, T.ISIZE, T.RCOLLSIZE, coll)[..., 3:]
    return np.ascontiguousarray(itab, np.float32), np.ascontiguousarray(itabcoll, np.float32)


@lru_cache(maxsize=4)
def init_three_moment(root: str):
    from gpuwm.core import p3_tables as T
    tables = _held(_three_moment_table(root), T.FORTRAN_ITAB3_SHA256, T.FORTRAN_ITABCOLL3_SHA256)
    return (*tables, *T.generate_rain_tables())


@lru_cache(maxsize=4)
def init_table2(root: str):
    """The ice-ice collection tables of the two-category scheme (52)."""
    from gpuwm.core import p3_tables as T
    return _held((T.load_lookup_table_2(root),), T.FORTRAN_ITABCOLLI_SHA256)[0]


def pinned_native_rain():
    """The rain tables of one Linux build of WRF, to its last bit: only strict numerics (``GPUWM_NUMERICS=strict``) asks."""
    raise RuntimeError("P3 with GPUWM_NUMERICS=strict needs ArWen's rw-p3 library, which has no Mac build")


def install() -> bool:
    """Puts these in ``gpuwm.core.p3_rust``, whose callers look its functions up at each use.  True when they are there."""
    if sys.platform != "darwin":
        return False
    try:
        from gpuwm.core import p3_rust
    except ImportError:                      # ArWen not installed (yet), or one without P3's library
        return False
    for ours in (init_two_moment, init_three_moment, init_table2, pinned_native_rain):
        own = getattr(p3_rust, ours.__name__, None)
        if own is not None and not hasattr(own, "_library"):
            setattr(p3_rust, ours.__name__, _either(p3_rust, own, ours))
    return True


def _either(p3_rust, own, ours):
    def call(*args):
        try:
            p3_rust.resolve()
        except FileNotFoundError:
            if p3_rust.os.environ.get(p3_rust.P3_BRIDGE_ENV):
                raise                        # (a library named by hand and not there: say so)
            return ours(*args)
        return own(*args)

    call._library = own
    call.__name__, call.__doc__ = own.__name__, own.__doc__
    return call
