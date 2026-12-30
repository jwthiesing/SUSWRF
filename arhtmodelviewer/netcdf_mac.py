"""The tables of RTE-RRTMGP radiation on a Mac, read without ArWen's NetCDF program.

ArWen reads every NetCDF file by running ``rw_netcdf`` (``gpuwm.netcdf_bridge``), of which its package has Windows and Linux
builds only.  The physics suites with RTE-RRTMGP open four files that way at a run's start: the coefficients of gases and of
clouds, long wave and short wave, which are in the package.  Those four, and no other file, are read here with the netCDF4
package.  Each is held to the SHA-256 ArWen's own receipt of them has (``gpuwm/data/rrtmgp_k_distribution_bytes.json``).

What comes out is what ``rw_netcdf`` hands over: every number as binary64, characters as bytes, NaN where nothing was written.
A program that is there (built, or named by ``GPUWM_RW_NETCDF``) is used instead.  Nothing here acts on Windows or Linux.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

_STORED = {"i1": "I8", "i2": "I16", "i4": "I32", "i8": "I64", "u1": "U8", "u2": "U16", "u4": "U32", "u8": "U64",
           "f4": "F32", "f8": "F64", "S1": "Char"}           # (the names ArWen's program has for the types)


@lru_cache(maxsize=1)
def pins() -> dict:
    """{file name: SHA-256} of the tables read here."""
    import gpuwm
    receipt = Path(gpuwm.__file__).parent / "data" / "rrtmgp_k_distribution_bytes.json"
    try:
        return dict(json.loads(receipt.read_text(encoding="utf-8"))["tables"])
    except (OSError, KeyError, ValueError):                  # another ArWen: its own refusal stands
        return {}


@lru_cache(maxsize=1)
def _table_class():
    from gpuwm import netcdf_bridge as B
    from gpuwm.io.netcdf_serialization import NETCDF4_IO_LOCK

    class Table(B.Dataset):
        """ArWen's own Dataset, its variables and its caching, over the netCDF4 package."""

        def __init__(self, path):
            self.path, self._words = Path(path), None          # (_words: ArWen 3.1.4 closes it)
            with self._file() as f:
                self.format, self.metadata, self.extent_checked = f.data_model, {}, False
                self.dimensions = {k: B.Dimension(k, len(d), unlimited=d.isunlimited()) for k, d in f.dimensions.items()}
                self.global_attributes = B.Attributes(_attributes(f))
                self.variables = {k: B.Variable(self, dict(name=k, dimensions=v.dimensions, shape=v.shape, attributes=_attributes(v),
                                                           dtype=_STORED[np.dtype(v.dtype).str[1:]])) for k, v in f.variables.items()}

        @contextlib.contextmanager
        def _file(self):
            import netCDF4
            blob = self.path.read_bytes()
            found, pin = hashlib.sha256(blob).hexdigest(), pins()[self.path.name]
            if found != pin:
                raise B.NetcdfFileError(f"{self.path} is not the table ArWen {_version()} knows (SHA-256 {found}, not {pin})", path=self.path)
            with NETCDF4_IO_LOCK, netCDF4.Dataset(self.path.name, memory=blob) as f:      # (HDF5 takes one thread at a time)
                f.set_auto_maskandscale(False)
                f.set_auto_chartostring(False)
                yield f

        def _decode(self, name, *, raw=False, scale=True, **other):
            if any(v is not None for v in other.values()):
                raise B.NetcdfDecodeError(f"{self.path}: a Mac reads whole variables of this file only")
            with self._file() as f:
                out = {k: (self._values_of(f.variables[k], raw), ()) for k in ([name] if isinstance(name, str) else name)}
            return out[name] if isinstance(name, str) else out

        def _values_of(self, v, raw):
            words = np.asarray(v[...])
            if words.dtype.kind == "S":
                return words
            for k in v.ncattrs():                            # (none of the four has any of these but a _FillValue of NaN)
                if k in ("scale_factor", "add_offset", "missing_value") or k == "_FillValue" and not np.isnan(v.getncattr(k)):
                    raise B.NetcdfDecodeError(f"{self.path}: {v.name} has a {k}, which a Mac does not apply")
            values = words.astype("<f8")
            return values if raw else B._mask_default_fill(self.variables[v.name], values, {})

    return Table


def _version() -> str:
    import gpuwm
    return getattr(gpuwm, "__version__", "")


def _attributes(of) -> dict:
    return {k: v if isinstance(v, str) else np.asarray(v).tolist() for k, v in ((k, of.getncattr(k)) for k in of.ncattrs())}


def install() -> bool:
    """Puts these in ``gpuwm.netcdf_bridge``, from which ``gpuwm.core.rrtmgp`` takes ``open_dataset`` when it is imported: before that."""
    if sys.platform != "darwin":
        return False
    try:
        from gpuwm import netcdf_bridge as B
    except ImportError:                                      # ArWen not installed (yet), or one without this reader
        return False
    own = B.open_dataset
    if hasattr(own, "_library"):
        return True

    def open_dataset(path, *, executable=None):
        if executable is None and Path(path).name in pins() and Path(path).is_file() and B.find_netcdf_bin() is None:
            return _table_class()(path)
        return own(path, executable=executable)

    open_dataset._library, open_dataset.__doc__ = own, own.__doc__
    B.open_dataset = open_dataset
    return True
