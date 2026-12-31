"""One launch on the GPU and on the processor from the same inputs, compared field by field.  Used by check.py, verify mode and the live check.

A field is one array the kernel was given: never one number for a kernel, where a small field that is all wrong would drown in a large one.
"""
from __future__ import annotations

import ctypes
import functools
import re

import numpy as np

from . import rt
from .arrays import ndarray
from .rt import address


#: What a field may be off by; docs/METAL.md has the measurements.  Largest error over the field's largest value (measured: up to 2e-5)
PEAK = 1e-4
#: ... over the largest value of its own level (measured: up to 9e-4, in levels far below the field's peak)
SLAB = 1e-2
#: ... rms over the rms of what the launch changed, unless the error is rounding of the values themselves (measured: up to 5e-7 of their rms)
CHANGE, ROUNDING = 1e-2, 2e-6
#: a field over those is run on the processor again with its inputs moved by one unit in the last place, this many times: a cell the
#: processor itself moves as much by that (x SPREAD) is rounding that met a threshold or a cancellation, not a fault
NUDGES, SPREAD = 16, 4.0
#: ... and in this many rounds: more only while cells are left (a small remainder of large terms, as the soil's energy budget, moves by chance)
ROUNDS = 4
#: ... and of the cells the nudges did not hit, at most this many per one they did (thresholds are met by chance; measured: 3 beside 11)
LEFT = 0.5


#: known and harmless: Apple GPUs take subnormal numbers as zero (so do we here), and what they leave out can make a value next to nothing
#: zero.  A level under this share of its field's largest value is compared with that, not with its own
NOTHING, TINY = 1e-20, float(np.finfo(np.float32).tiny)


def over(e) -> bool:
    """Whether a field's errors (errors()) are more than rounding."""
    return bool(e["ints"] or e["nans"] or e["peak"] > PEAK or e["slab"] > SLAB or e["change"] > CHANGE and e["rms"] > ROUNDING)


def _f8(x):
    with np.errstate(all="ignore"):
        y = x.astype(np.float64)
        return np.where(np.abs(y) < TINY, 0.0, y) if x.dtype == np.float32 else y


def _rms(x) -> float:
    return float(np.sqrt((x * x).mean())) if x.size else 0.0


def errors(cpu, gpu, before, skip=None) -> dict | None:
    """What differs in one field (but for the cells in ``skip``); None when every byte is the same.

    ``ints``, ``nans``: whole numbers, and NaN or infinity, that are not the same.  ``peak``: the largest error over the field's largest value.
    ``rms``: over the field's own rms.  ``change``: the rms error over the rms of what the launch changed (1: the store is missing).
    ``slab``: the largest error of one level (first index; or a short last one) over that level's largest value, for a level that is all wrong in a field with much larger ones."""
    if cpu.tobytes() == gpu.tobytes():
        return None
    if cpu.dtype.kind != "f":
        return dict(cells=int((cpu != gpu).sum()), ints=int((cpu != gpu).sum()), nans=0, peak=0.0, rms=0.0, change=0.0, slab=0.0, size=0.0)
    a, g, b = _f8(cpu), _f8(gpu), _f8(before)
    ok = np.isfinite(a) & np.isfinite(g)
    nans = int((~ok & ~((np.isnan(a) & np.isnan(g)) | (a == g))).sum())
    d, m = np.where(ok if skip is None else ok & ~skip, np.abs(np.where(ok, a, 0) - np.where(ok, g, 0)), 0), np.where(ok, np.abs(np.where(ok, a, 0)), 0)
    big, ma = float(d.max(initial=0)), float(m.max(initial=0))
    if not big and not nans:                                                # (+0 against -0, or NaNs of other bits)
        return None
    step = np.where(ok & np.isfinite(b), a - np.where(np.isfinite(b), b, 0), 0)
    step = np.where(ok, step, 0)
    r = dict(cells=int((d > 0).sum()), ints=0, nans=nans, peak=big / (ma or 1), rms=_rms(d) / (_rms(m) or 1), change=_rms(d) / (_rms(step) or 1), size=ma)
    r["slab"] = r["peak"]
    if a.ndim > 1:
        for x, y in [(d, m)] * (1 < a.shape[0] <= 256) + [(np.moveaxis(d, -1, 0), np.moveaxis(m, -1, 0))] * (1 < a.shape[-1] <= 16):
            dk, mk = (v.reshape(v.shape[0], -1).max(1) for v in (x, y))
            r["slab"] = max(r["slab"], float((dk / np.where(mk > 0, np.maximum(mk, NOTHING * ma), ma or 1)).max()))
    return r


def _span(field) -> int:
    """Bytes from a field's first to the end of its last."""
    return sum((n - 1) * s for n, s in zip(field[3], field[4])) + field[2].itemsize


@functools.lru_cache(maxsize=16)
def _declared(code: str) -> dict:
    """{index: (name, type)} of the arrays a kernel's source names in a table of addresses: ``#define a7 ((bool*)ptrs[7])`` (RUC's scratch)."""
    return {int(n): (name, ty) for name, ty, n in re.findall(r"#define\s+(\w+)\s+\(\(\s*(\w+)\s*\*\s*\)\s*ptrs\[(\d+)\]\s*\)", code)}


def _types(f, names, args) -> dict:
    """{address: (name, dtype)} of the memory behind a table ``ptrs``, where the source says what is there.  One address can go by several
    names (work space used again): it has a type if they agree."""
    table = next((a for n, a in zip(names, args) if n == "ptrs" and isinstance(a, np.ndarray) and a.dtype.kind == "u" and a.itemsize == 8), None)
    said = _declared(f._module.code) if table is not None else {}
    out, table = {}, np.asarray(table).ravel() if said else ()
    for k, p in enumerate(table):
        name, ty = said.get(k, ("", ""))
        dt = {"real": np.float32, "float": np.float32, "bool": np.uint8}.get(ty)
        was = out.get(int(p))
        out[int(p)] = (was[0], dt if was[1] == dt else None) if was else (name, dt)
    return {p: (n, np.dtype(d)) for p, (n, d) in out.items() if d is not None}


class Side:
    """The memory a launch can reach: every block it is given, those in structs and tables too."""

    def __init__(self, f, g, b, args):
        L = rt.lib()
        packed, refs, kept, self._alive = f._pipe.pack(g, b, args)
        names = f._pipe.names
        self.fields = []                                                    # (name, region, dtype, shape, strides, whether the kernel may write, offset)
        self.regions, here = {}, set()
        for (is_ptr, ty, write, _), name, a in zip(f._pipe.args, names, args):
            if is_ptr and isinstance(a, np.ndarray) and a.size and a.dtype.kind in "fiub" and min(a.strides, default=0) >= 0:
                p, write = address(a), write and not ty.lstrip().startswith("const")
                here.add(p)
                # one array given twice (an unused output gets another's) is one field, under the name it is written by
                k = next((k for k, q in enumerate(self.fields) if q[1:5] == (p, a.dtype, a.shape, a.strides)), None)
                if k is None:
                    self.fields.append((name, p, a.dtype, a.shape, a.strides, write, 0))
                elif write and not self.fields[k][5]:
                    self.fields[k] = (name, p, a.dtype, a.shape, a.strides, write, 0)
        ptrs = {int.from_bytes(packed[o:o + 8], "little"): w for o, w in refs}
        ptrs.update((p, True) for p in kept)
        # one region a block, from the first address in it: a table can hold hundreds of addresses in one (RUC's scratch), and a copy
        # from each of them to the block's end was 9.2 GB, and about six are held
        self.block, end = {}, 0
        for p in sorted(ptrs.keys() | here):
            if p >= end:
                at, end = p, p + L.mr_extent(p)
                self.regions[at] = np.frombuffer((ctypes.c_char * (end - at)).from_address(at), np.uint8)
            self.block[p] = at
        # a view can stand for more than its shape: work space handed over as its first part, then used whole (what lies past the next
        # address is that one's: compared from each, a block with 28 arrays was compared 28 times)
        starts = sorted(ptrs.keys() | here)                                 # (RUC's scratch is one block with an address for each array in it)
        for p in here:
            own = [q for q in self.fields if q[1] == p]
            name, _, dt, *_ = max(own, key=_span)
            at = (_span(max(own, key=_span)) + dt.itemsize - 1) // dt.itemsize * dt.itemsize
            n = min([self._left(p) - at] + [q - p - at for q in starts if q >= p + at][:1]) // dt.itemsize
            if n > 0:
                self.fields.append((f"{name} (past its shape)", p, dt, (n,), (dt.itemsize,), False, at))
        types = _types(f, names, args)
        for k, p in enumerate(sorted(ptrs.keys() - here)):                  # named by nothing: words, read as binary32, up to the next address
            n = min([self._left(p)] + [q - p for q in starts if q > p][:1]) // 4
            if n:
                name, dt = types.get(p, (f"address {k}", np.dtype(np.float32)))
                n = n * 4 // dt.itemsize
                self.fields.append((name, p, dt, (n,), (dt.itemsize,), ptrs[p], 0))

    def _left(self, p) -> int:
        """Bytes from an address to the end of its block."""
        b = self.block[p]
        return b + self.regions[b].size - p

    def save(self) -> dict:
        return {p: r.copy() for p, r in self.regions.items()}

    def put(self, saved) -> None:
        for p, r in self.regions.items():
            r[:] = saved[p]

    def view(self, saved, field):
        _, p, dt, shape, strides, _w, at = field
        b = self.block[p]
        return np.ndarray(shape, dt, saved[b], p - b + at, strides)


def _floats(x) -> bool:
    """Whether words found behind an address look like binary32 numbers, not integers or addresses."""
    with np.errstate(all="ignore"):
        a = np.abs(x)
        return bool(np.isfinite(a).all() and ((a == 0) | (a > 1e-25) & (a < 1e12)).all() and a.any())


def _nudged(x, rng):
    """Floats moved by one unit in the last place, up, down or not at all (zero stays zero)."""
    x = np.asarray(x)
    to = np.where(x == 0, 0, rng.integers(-1, 2, x.shape)).astype(np.int8)
    with np.errstate(all="ignore"):
        return np.where(to == 0, x, np.nextafter(x, np.where(to > 0, np.inf, -np.inf).astype(x.dtype)))


def _nudged_value(a, rng):
    """The same for an argument passed by value, a struct's floats included."""
    if isinstance(a, np.floating) and a.dtype == np.float32:
        return _nudged(a, rng)[()].astype(np.float32)
    if isinstance(a, (np.void, np.ndarray)) and a.dtype.names and (a.ndim == 0 or a.size == 1):
        a = a.copy()
        for n in a.dtype.names:
            if a.dtype[n] == np.float32:
                a[n] = _nudged(a[n], rng)
    return a


def _disturbed(side, before, still):
    """The inputs with the fields in ``still`` moved a little: a store that gives what was there already then shows."""
    s = {p: r.copy() for p, r in before.items()}
    for f in still:
        v = side.view(s, f)
        if f[0].startswith("address ") and not _floats(side.view(before, f)):
            # what is there may be flags or indices, and a flag that is neither 0 nor 1 means nothing: each processor reads it its own way.
            # Zeros become the word whose every byte is 1 (true, or a tiny number); other words stay
            w = v.view(np.uint32)
            if not w.any():
                w[...] = 0x01010101
            continue
        with np.errstate(all="ignore"):
            top = np.abs(v[np.isfinite(v)]).max(initial=0)
            v += np.abs(v) * np.float32(2.0 ** -6) + np.float32(top * 2.0 ** -10 or 2.0 ** -20)
    return s


def _pushed(side, before, args, rng):
    """Inputs far from the storm's, for a kernel that did nothing with the storm's: each field 1, 32 or 1024 x as large, zeros made small numbers."""
    s = {p: r.copy() for p, r in before.items()}
    for f in side.fields:
        if f[2] == np.float32 and not f[0].startswith("address "):
            v = side.view(s, f)
            top = np.abs(v[np.isfinite(v)]).max(initial=0)
            v[...] = np.where(v == 0, rng.uniform(0, top or 0.01, v.shape), v * rng.choice([1, 32, 1024])).astype(np.float32)
    return s, tuple(np.float32(0.01) if isinstance(a, np.float32) and a == 0 else a for a in args)


def both(f, g, b, args, shmem, probe=True) -> dict:
    """Launch kernels.Function ``f`` on both; the memory is left as the processor has it.

    A field over the tolerances is judged again without the cells where rounding decides (NUDGES): ``sensitive`` of them, ``raw`` the errors with them.

    -> dict(fields={name: errors or None, for every field that a side changed}, still=[fields it may write that neither changed],
    outside=bytes that differ outside every named field, gpu_error=str or None).  Raises NotOnMetal when the GPU cannot take the launch."""
    rt.sync()
    side = Side(f, g, b, args)
    before = side.save()
    cpu_f = f.same_text()
    out = dict(fields={}, still=[], outside=0, gpu_error=None)

    def run(start, args=args):
        side.put(start)
        try:
            f._launch(g, b, args, shmem)
            rt.sync()
        except rt.MetalError as e:
            out["gpu_error"] = str(e)[:300]
        gpu = side.save()
        side.put(start)
        cpu_f(g, b, args, shmem)
        return gpu, side.save()

    def excuse(bad, start, cpu, gpu):
        """The errors of the fields ``bad`` without the cells where the processor's own answer moves as much for a nudge of the inputs."""
        rng = np.random.default_rng(1)
        moved = {fd[0]: 0.0 for fd in bad}
        def cells(fd):
            """(which cells of a field are over the limits, which of all its cells the nudges explain)"""
            c, m = (side.view(x, fd) for x in (cpu, gpu))
            size = out["fields"][fd[0]]["size"]
            with np.errstate(all="ignore"):
                d, top = np.nan_to_num(np.abs(_f8(c) - _f8(m))), np.nan_to_num(np.abs(_f8(c)))
            limit = np.full(c.shape, PEAK * size)
            if c.ndim > 1 and c.shape[0] <= 256:
                limit = np.minimum(limit, SLAB * np.maximum(top.max(tuple(range(1, c.ndim)), keepdims=True), NOTHING * size))
            fine = d <= SPREAD * moved[fd[0]]
            return d > limit, fine

        for turn in range(NUDGES * ROUNDS):
            if turn and turn % NUDGES == 0 and not any((off & ~fine).any() for off, fine in map(cells, bad)):
                break
            s = {p: r.copy() for p, r in start.items()}
            for fd in side.fields:
                if fd[2] == np.float32 and (not fd[0].startswith("address ") or _floats(side.view(start, fd))):
                    v = side.view(s, fd)
                    v[...] = _nudged(v, rng)
            side.put(s)
            cpu_f(g, b, tuple(a if isinstance(a, np.ndarray) and not a.dtype.names else _nudged_value(a, rng) for a in args), shmem)
            now = side.save()
            for fd in bad:
                with np.errstate(all="ignore"):
                    moved[fd[0]] = np.fmax(moved[fd[0]], np.abs(_f8(side.view(now, fd)) - _f8(side.view(cpu, fd))))
        side.put(cpu)
        for fd in bad:
            c, m, o = (side.view(x, fd) for x in (cpu, gpu, start))
            was = out["fields"][fd[0]]
            off, fine = cells(fd)
            hit, left = int((off & fine).sum()), int((off & ~fine).sum())
            e = errors(c, m, o, fine | off if left <= LEFT * hit else fine)
            out["fields"][fd[0]] = dict(e or dict(was, cells=0, peak=0.0, rms=0.0, change=0.0, slab=0.0), raw=was, sensitive=hit, left=left)

    gpu, cpu = run(before)
    still = []
    seen = {p: np.zeros(r.size, bool) for p, r in cpu.items()}
    for fd in side.fields:
        name, p, dt, _, _, write, at = fd
        for q, was in seen.items():                                         # (blocks reached by several addresses overlap)
            if q < p + at + _span(fd) and p + at < q + was.size:
                was[max(p + at - q, 0):p + at + _span(fd) - q] = True
        c, m, o = (side.view(x, fd) for x in (cpu, gpu, before))
        same = c.tobytes() == o.tobytes()
        if not same or m.tobytes() != o.tobytes():
            out["fields"][name] = errors(c, m, o)
        elif write and dt == np.float32:
            still.append(fd)
        elif write:
            out["still"].append(name)
    out["outside"] = sum(int(((cpu[p] != gpu[p]) & ~seen[p]).sum()) for p in cpu if not np.array_equal(cpu[p], gpu[p]) and not seen[p].all())
    bad = [fd for fd in side.fields if fd[2].kind == "f" and (e := out["fields"].get(fd[0])) and over(e) and not e["nans"]]
    if bad and out["gpu_error"] is None:
        excuse(bad, before, cpu, gpu)
    if still and probe and out["gpu_error"] is None:
        start = _disturbed(side, before, still)
        gpu2, cpu2 = run(start)
        for fd in still:
            c, m, o = (side.view(x, fd) for x in (cpu2, gpu2, start))
            if c.tobytes() == o.tobytes() and m.tobytes() == o.tobytes():
                out["still"].append(fd[0])
                continue
            e = errors(c, m, o)
            out["fields"][fd[0]] = None if e is None else dict(e, probe=True)
        side.put(cpu)
    else:
        out["still"] += [fd[0] for fd in still]
    if probe and not out["fields"] and out["gpu_error"] is None and any(fd[5] for fd in side.fields):
        start, given = _pushed(side, before, args, np.random.default_rng(2))
        gpu3, cpu3 = run(start, given)
        for fd in side.fields:
            c, m, o = (side.view(x, fd) for x in (cpu3, gpu3, start))
            if c.tobytes() != o.tobytes() or m.tobytes() != o.tobytes():
                e = errors(c, m, o)
                out["fields"][fd[0]] = None if e is None else dict(e, probe=True)
        out["still"] = [n for n in out["still"] if n not in out["fields"]]
        side.put(cpu)
    return out


def verdict(r) -> str | None:
    """What is wrong in both()'s result, or None."""
    if r["gpu_error"]:
        return "the GPU gave up: " + r["gpu_error"]
    if r["outside"]:
        return f"{r['outside']} bytes outside the kernel's fields differ"
    bad = []
    for n, e in r["fields"].items():
        # (a disturbed field starts from made-up values: only a store that is missing or plainly wrong counts)
        if e and (e["ints"] or e["nans"] or (e["change"] > 0.1 and e["rms"] > ROUNDING * 10 if e.get("probe") else over(e))):
            bad.append(f"{n}: " + (f"{e['ints']} whole numbers differ" if e["ints"] else f"{e['nans']} NaN or infinities differ" if e["nans"] else
                                   f"off by {e['peak']:.1e} of its largest value, {e['slab']:.1e} of a level's, {e['change']:.1e} of what the kernel changed"))
    return "; ".join(bad) or None
