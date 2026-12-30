"""WRF's lookup tables in Fortran record files, read on a Mac without ArWen's compiled reader.

``gpuwm.core.wrf_table_rust.read_f32_records`` reads Jensen-ISHMAEL's three tables (mp_physics 55) through a library of which
ArWen's package has no Mac build.  It holds a file to its SHA-256 and takes the values out of its records; so does this.  Any
other table it is asked for goes the same way.  Nothing here acts on Windows or Linux, nor where ArWen's library is there.

    python -m arhtmodelviewer.wrf_tables_mac      fetches the three (76 MB) from WRF's repository, as Setup.cmd does on Windows
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np


def read_f32_records(path, *, sha256: str, count: int, values: int):
    """``count`` Fortran sequential records of ``values`` binary32 numbers each -> float32 (count, values)."""
    if count <= 0 or values <= 0:
        raise ValueError("WRF table record counts must be positive")
    blob = Path(path).read_bytes()
    found = hashlib.sha256(blob).hexdigest()
    if found != sha256:
        raise ValueError(f"WRF table {path}: SHA-256 {found}, not {sha256}")
    if len(blob) != count * (4 * values + 8):
        raise ValueError(f"WRF table {path}: {len(blob)} bytes, not {count} records of {values} values")
    words = np.frombuffer(blob, np.uint32).reshape(count, values + 2)
    for order in "<>":                                  # (WRF is built to write big-endian; the markers around a record say which it is)
        w = words.view(order + "u4")
        if (w[:, 0] == 4 * values).all() and (w[:, -1] == 4 * values).all():
            return np.ascontiguousarray(words[:, 1:-1].view(order + "f4"), np.float32)
    raise ValueError(f"WRF table {path}: its records are not {values} values long")


def _sha(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(root: Path | None = None) -> bool:
    """The tables of mp_physics 55 into ``root``, each held to ArWen's size and SHA-256 before it takes its name; True when one was missing."""
    import ssl
    import urllib.request
    from gpuwm.core.ishmael import ISHMAEL_TABLE_ASSETS, TABLE_URL_BASE, table_root
    try:
        import certifi
        trust = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        trust = ssl.create_default_context()
    root = Path(root or table_root())
    root.mkdir(parents=True, exist_ok=True)
    due = [a for a in ISHMAEL_TABLE_ASSETS if not (root / a.filename).is_file() or _sha(root / a.filename) != a.sha256]
    for a in due:
        part = root / (a.filename + ".part")
        try:
            for left in (2, 1, 0):
                try:
                    with urllib.request.urlopen(f"{TABLE_URL_BASE}/{a.filename}", timeout=30, context=trust) as r, open(part, "wb") as f:
                        while block := r.read(1 << 20):
                            f.write(block)
                    if part.stat().st_size == a.bytes and _sha(part) == a.sha256:
                        break
                    raise OSError(f"{a.filename} did not arrive as ArWen knows it")
                except OSError:
                    if not left:
                        raise
            part.replace(root / a.filename)
        finally:
            part.unlink(missing_ok=True)
    return bool(due)


def install() -> bool:
    if sys.platform != "darwin":
        return False
    try:
        from gpuwm.core import tempo_rust, wrf_table_rust
    except ImportError:                                 # ArWen not installed (yet), or one without this library
        return False
    own = wrf_table_rust.read_f32_records
    if hasattr(own, "_library"):
        return True

    def read(path, **how):
        try:
            tempo_rust.resolve()
        except FileNotFoundError:
            return read_f32_records(path, **how)
        return own(path, **how)

    read._library = own
    wrf_table_rust.read_f32_records = read
    return True


if __name__ == "__main__":
    import arhtmodelviewer  # noqa: F401  -- names the table root
    try:
        print("Jensen-ISHMAEL's tables: " + ("downloaded and checked" if fetch() else "already there and right"))
    except OSError as e:
        raise SystemExit(f"Jensen-ISHMAEL's tables were not downloaded: {e}")
