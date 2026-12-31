"""What the accuracy check (check.py) found, one file per key in runtime/cache/metal: a kernel's result can change with macOS (its Metal
compiler), the GPU, or our own translation, so a changed key means the check is due again."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import time

from . import CACHE, HERE

_CODE = ("cu2msl.py", "shim.metal", "soft64.metal", "translate.py", "kernels.py", "ops.py", "verify.py", "runtime/metal_rt.mm")
REST = 3 * 86400.0                                                          # s until a check that did not finish twice is tried again
_PARTS = None
_FAILED = None


def macos() -> str:
    """The build ("25F84"), which security updates change too, not only the version."""
    n = ctypes.c_size_t(64)
    b = ctypes.create_string_buffer(64)
    libc = ctypes.CDLL(None)
    return b.value.decode() if libc.sysctlbyname(b"kern.osversion", b, ctypes.byref(n), None, 0) == 0 else "?"


def parts() -> dict:
    """What the key is made of."""
    global _PARTS
    if _PARTS is None:
        from importlib.metadata import PackageNotFoundError, version
        from . import rt
        from .cu2msl import NOINLINE
        try:
            arwen = version("gpuwm")
        except PackageNotFoundError:
            arwen = "none"
        h = hashlib.sha256()
        for f in _CODE:
            h.update((HERE / f).read_bytes())
        how = " ".join((NOINLINE, os.environ.get("GPUWM_BINARY32", "all"), os.environ.get("ARHTMODELVIEWER_METAL_MATH", "")))
        _PARTS = dict(macos=macos(), gpu=rt.device()[0], code=h.hexdigest()[:16], arwen=arwen, how=how)
    return _PARTS


def path():
    return CACHE / f"check-{hashlib.sha256(json.dumps(parts(), sort_keys=True).encode()).hexdigest()[:16]}.json"


def _read(p) -> dict | None:
    try:
        d = json.loads(p.read_text())
        return d if isinstance(d.get("kernels"), dict) and isinstance(d.get("failed"), dict) else None
    except (OSError, ValueError, AttributeError):
        return None


def load() -> dict | None:
    """This key's record, or None: the check is due."""
    return _read(path())


def newest() -> dict | None:
    """The last record of any key on this Mac."""
    for p in sorted(CACHE.glob("check-*.json"), key=lambda p: -p.stat().st_mtime):
        if d := _read(p):
            return d
    return None


def why_due() -> str | None:
    """Why the check has to run, or None."""
    d = load()
    if d is not None and (not d.get("partial") or d.get("stopped", 0) >= 2 and time.time() - path().stat().st_mtime < REST):    # (twice without a result: not at every start)
        return None
    old = newest()
    if old is None or d is not None:
        return "it has not run on this Mac yet"
    a, b = old.get("parts", {}), parts()
    names = dict(macos="macOS", gpu="the GPU", code="the translation to Metal", arwen="ArWen", how="the numerics settings")
    return "changed since the last one: " + ", ".join(names[k] + (f" ({a.get(k)} -> {b[k]})" if k in ("macos", "gpu", "arwen") else "") for k in b if a.get(k) != b[k])


def save(d) -> None:
    global _FAILED
    d = dict(d, parts=parts(), when=time.strftime("%Y-%m-%d %H:%M"))
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(d, indent=1))
    os.replace(tmp, p)
    _FAILED = None


def failed() -> dict:
    """{kernel: why} that this Mac's GPU gets wrong: the processor runs them.  Until the check has run for a new key, the last key's."""
    global _FAILED
    if _FAILED is None:
        d = load() or newest()
        _FAILED = dict(d["failed"]) if d else {}
    return _FAILED


def begun() -> None:
    """The check begins.  It counts as not finished until save() has its result: a freeze or a restart of the Mac tells nobody."""
    d = load() or dict(kernels={}, failed=dict(failed()), partial=True)
    if d.get("partial"):
        n = d.get("stopped", 0)
        save(dict(d, stopped=n + 1, before=n))


def put_off() -> None:
    """The user stopped the check (Ctrl+C): this try does not count."""
    d = load()
    if d and d.get("partial") and "before" in d:
        save(dict(d, stopped=d["before"]))


def add(name: str, why: str | None) -> None:
    """The live check's: one more kernel checked, failed if ``why``."""
    d = load() or dict(kernels={}, failed=dict(failed()), partial=True)     # (partial: the check itself is still due)
    d["kernels"].setdefault(name, dict(status="failed" if why else "ok", live=True))
    if why:
        d["failed"][name] = why
    save(d)
