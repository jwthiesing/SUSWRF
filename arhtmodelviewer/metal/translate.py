"""CUDA source to Metal source, cached on disk.  The translator is cu2msl.py + shim.metal + soft64.metal (agent_metal/merged, unchanged); this is the only place that knows it.

``spec(code, options, name)`` -> dict(msl, args=[[kind, type, alignment or 0], ...], sync, dyn, globals, soft, body) or raises Untranslatable."""
from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import threading

from . import CACHE, HERE

_ID = None


class Untranslatable(Exception):
    pass


def _id() -> str:
    global _ID
    if _ID is None:
        _ID = hashlib.sha256((HERE / "cu2msl.py").read_bytes() + (HERE / "shim.metal").read_bytes() + (HERE / "soft64.metal").read_bytes() + b"3" + os.environ.get("CC_NOINLINE", "").encode()).hexdigest()[:16]
    return _ID


#: ArWen's numerics on this backend, set by metal.activate() before gpuwm compiles anything.  Metal has no binary64, and "all" puts every
#: unit in ArWen's binary32 form ("1" is only its measured list, which leaves the advection, turbulence and some microphysics units in binary64:
#: they would compute in slow software binary64).  A value the user has set stays.
NUMERICS = {"GPUWM_BINARY32": "all"}


def set_numerics() -> None:
    for k, v in NUMERICS.items():
        os.environ.setdefault(k, v)


def source_for(code, options):
    """ArWen's binary32 form of the source, which its own compile route uses by default (Metal has no fp64)."""
    from ..cpu.kernels import one_meaning
    code = one_meaning(code)
    try:
        from gpuwm import fp32
    except ImportError:
        return code
    return fp32.source_for(code, tuple(options or ()))


def _first_values(m) -> str:
    """The module's written variables (struct cc_globals) at their first values, as hex."""
    b = b""
    for ty, _v, n, init in m.mutable:
        f = {"float": "f", "int": "i", "uint": "I", "long": "q", "ulong": "Q"}.get(ty)
        if f is None:
            raise Untranslatable(f"a module variable of type {ty}")
        z = struct.calcsize(f)
        b += b"\0" * (-len(b) % z)
        b += struct.pack("<" + f, (float if f == "f" else lambda t: int(t, 0))((init or "0").strip().rstrip("fuUlL"))) * max(n, 1)
    return (b + b"\0" * (-len(b) % 16)).hex()


def _own(d) -> str:
    """The kernel's own part of the text, without the libraries in front."""
    text = d["msl"][len((HERE / "shim.metal").read_text()) + 1:]
    soft = (HERE / "soft64.metal").read_text()
    return text[len(soft) + 1:] if text.startswith(soft) else text


def globals_users(code: str, options) -> set:
    """The module's kernels that use a variable some kernel writes: they have to run on the same side."""
    if not re.search(r"(?m)^\s*(?:static\s+)?__device__[^(){};]*(?:=[^;{}]*)?;", code):
        return set()                                         # (no variable at all: the usual module, and quick)
    from . import cu2msl
    options = [str(o) for o in (options or ())]
    m = cu2msl.Module(source_for(code, options), options)
    names = [g[1] for g in getattr(m, "mutable", ())]
    return {k for k in m.kernels if any(re.search(rf"\b{v}\b", f[4]) for v in names for x in m.reach(k) for f in m.fns.get(x, ()))}


def spec(code: str, options, name: str, spill: bool = False) -> dict:
    options = [str(o) for o in (options or ())]
    code = source_for(code, options)
    key = hashlib.sha256("\n".join([_id(), json.dumps(options), name, str(spill), code]).encode()).hexdigest()[:32]
    path = CACHE / "msl" / f"{key}.json"
    try:
        d = json.loads(path.read_text())
    except (OSError, ValueError):
        from . import cu2msl
        try:
            m = cu2msl.Module(code, options)
            if name not in m.kernels:
                raise Untranslatable(f"no kernel {name} in the module")
            msl = m.translate(name, True) if spill else m.translate(name)
            d = dict(msl=msl, args=[[k, str(t), getattr(t, "align", 0)] for k, t in m.argtypes], sync=bool(m.sync), dyn=bool(m.dyn),
                     globals=_first_values(m) if getattr(m, "uses_globals", False) else None)
            d["soft"] = bool(m.soft) and re.search(r"\bcc_f64\b", _own(d)) is not None      # this kernel, not only its module, computes in software binary64
        except Exception as e:                  # noqa: BLE001 - a text translator can trip anywhere: the CPU then runs it
            d = dict(error=f"{type(e).__name__}: {e}"[:500])
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}-{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(d))
        os.replace(tmp, path)
    if "error" in d:
        raise Untranslatable(d["error"])
    d["body"] = _own(d)
    return d
