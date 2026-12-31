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
        _ID = hashlib.sha256((HERE / "cu2msl.py").read_bytes() + (HERE / "shim.metal").read_bytes() + (HERE / "soft64.metal").read_bytes() + b"4" + os.environ.get("CC_NOINLINE", "").encode()).hexdigest()[:16]
    return _ID


#: ArWen's numerics on this backend, set by metal.activate() before gpuwm compiles anything.  Metal has no binary64, and "all" puts every
#: unit in ArWen's binary32 form ("1" is only its measured list, which leaves the advection, turbulence and some microphysics units in binary64:
#: they would compute in slow software binary64).  A value the user has set stays.
NUMERICS = {"GPUWM_BINARY32": "all"}


def set_numerics() -> None:
    for k, v in NUMERICS.items():
        os.environ.setdefault(k, v)


#: products whose own middle is a subnormal number, which Apple GPUs take as 0: the same factors in another order.  P3's freezing of cloud
#: droplets has 1 / lamc^6, down to 1e-42 for the smallest droplets: none of them froze, where the processor froze them all in a step
SMALL = [(re.compile(r"P3_CONS6\s*\*\s*gam_q\s*\*\s*tmp1\s*\*\s*\(\s*dum\s*\*\s*dum\s*\)"), "(P3_CONS6 * gam_q * dum) * (tmp1 * dum)")]


def source_for(code, options):
    """ArWen's binary32 form of the source, which its own compile route uses by default (Metal has no fp64)."""
    from ..cpu.kernels import one_meaning
    code = one_meaning(code)
    try:
        from gpuwm import fp32
    except ImportError:
        return code
    code = fp32.source_for(code, tuple(options or ()))
    for was, now in SMALL:
        code = was.sub(now, code)
    return code


TABLE = re.compile(r"__constant__\s+(?:const\s+)?((?:\w+\s+)*?\w+)\s+(\w+)\s*(?:\[\s*(\d+)\s*\])?\s*;")
_C = {"double": "d", "gpuwm_w64": "d", "float": "f", "int": "i", "unsigned int": "I", "unsigned long long": "Q", "long long": "q"}


def table_sizes(code) -> dict:
    """{name: (struct code, count)} of the tables this text declares without values: their owner fills them (get_global)."""
    out = {}
    for ty, name, n in TABLE.findall(code):
        if " ".join(ty.split()) not in _C:
            raise Untranslatable(f"a table of type {ty}")
        out[name] = _C[" ".join(ty.split())], int(n or 1)
    return out


def with_tables(code, tables) -> str:
    """``code`` in its binary32 form with the tables' values ({name: bytes as the module's own text lays them out, with its struct code})
    written in.  A binary64 table is one of gpuwm_w64 there, which every use narrows to binary32: so is the value here."""
    def one(m):
        ty, name, n = m.groups()
        if name not in tables:
            raise Untranslatable(f"the table {name} has no values")
        c, raw = tables[name]
        v = struct.unpack(f"<{len(raw) // struct.calcsize(c)}{c}", raw)
        if ty.split()[-1] == "double":                       # (a text ArWen keeps in binary64 on purpose)
            raise Untranslatable(f"the table {name} is binary64")
        if c in "df" and not all(abs(x) < 3.4e38 for x in v):
            raise Untranslatable(f"the table {name} has values binary32 does not")
        if c in "df":
            t, v = "float", [f"{'-' if struct.pack('<f', x)[3] & 128 else ''}{float.hex(abs(struct.unpack('<f', struct.pack('<f', x))[0]))}f" for x in v]
        else:
            t, v = ty, [f"{x}{'ull' if c == 'Q' else 'll' if c == 'q' else 'u' if c == 'I' else ''}" for x in v]
        return f"__constant__ const {t} {name}" + (f"[{n}] = {{{', '.join(v)}}};" if n else f" = {v[0]};")
    return TABLE.sub(one, code)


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


def spec(code: str, options, name: str, spill: bool = False, tables: dict | None = None) -> dict:
    options = [str(o) for o in (options or ())]
    code = source_for(code, options)
    if tables:
        code = with_tables(code, tables)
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
