"""CuPy's kernel API on Metal: RawModule, RawKernel, the driver Module and their Function, each kernel on the GPU when it can be and
on the CPU backend's build of the same source when it cannot (the first launch builds that one).

A launch is encoded, not run: rt/metal_rt.mm decides when a batch goes to the GPU, and arrays.py when the CPU has to wait for one.
"""
from __future__ import annotations

import collections
import ctypes
import json
import logging
import os
import re
import struct
import threading
from pathlib import Path

import numpy as np

from arhtmodelviewer.cpu import kernels as _cpu
from arhtmodelviewer.cpu.kernels import (CompileError, DEFAULT_ATTRIBUTES, IMAGE_MAGIC, _FUNC_IDS,  # noqa: F401
                                         _dims, make_image)

from . import record, rt, translate
from .arrays import ADDRESSED, _touch, gpu_placed, ndarray, wrap
from .rt import POOL, address, host

log = logging.getLogger(__name__)
SIZES = {"float": 4, "real": 4, "int": 4, "uint": 4, "bool": 1, "long": 8, "ulong": 8, "size_t": 8, "char": 1, "uchar": 1, "short": 2,
         "ushort": 2, "gpuwm_w64": 8, "cc_f64": 8}
#: MTLMathMode: 0 safe (NaN and inf as IEEE has them), 1 relaxed, 2 fast.  Safe unless a module says otherwise: kernels test for NaN, and Thompson
#: fails in relaxed.  A module's own: ``RawModule.metal_math = 1`` before get_function, or its kernels' names here ("name=1 name=2").
MATH = 0
MATH_OF = {k: int(v) for k, _, v in (w.partition("=") for w in os.environ.get("ARHTMODELVIEWER_METAL_MATH", "").replace(",", " ").split()) if v}
#: the CPU answers these: self-tests of subnormal arithmetic, which Apple GPUs flush, a table of constants the CPU has reasons to build, and
#: Noah's column in its five forms: Apple's compiler gets its liquid soil water wrong, depending on what it inlines (docs/METAL.md)
KEEP_ON_CPU = {"rla_probe", "rp_probe", "rlw_probe", "rmcw_probe", "rls_radconst",
               "noah_column", "noah_column_urban", "noah_column_fasdas", "noah_column_urban_fasdas", "noah_column_irrigation",
               "cam_absorption", "cam_driver", "cam_driver_stage", "cam_emissivity", "cam_log10_variants", "cam_lw", "cam_sw",   # (stages of one memory: all on one side)
               "ysu_column_topo", "ysu_column_bep"}         # (as ysu_column, which went wrong on a shared GPU while kernels had calls, but not run there since)
SHARED_LIMIT = 32768                                   # bytes of threadgroup memory; a kernel's dynamic shared memory beyond it is device memory
SPILL_LIMIT = 2 << 30
#: "all", "none", or names: only those; "-name" (alone or among names) never
WANT = [w for w in os.environ.get("ARHTMODELVIEWER_METAL_KERNELS", "all").replace(",", " ").split()]
#: kernels that add this argument times something to their output, and so do nothing where it is 0 (sixth-order filtering on a grid finer than 2 km:
#: 5 % of a tornado zoom's step): not launched then
IDLE = {"diff6": "coef", "diff6_seam_u": "coef", "diff6_seam_v": "coef"}
#: each GPU launch also run on the CPU from the same inputs and compared (VERIFIED); the CPU's result is kept
VERIFY = os.environ.get("ARHTMODELVIEWER_METAL_VERIFY", "0") != "0"
VERIFIED: dict[str, dict] = {}
#: check.py's while it runs: ``made(function)`` hears of each new kernel, ``due(function)`` says whether a launch is run on both, ``result(function, verify.both's dict)`` takes the outcome
CHECKER = None
#: the CPU's build from the same binary32 text as the GPU's, for comparing like with like; else ArWen's own text, as the CPU backend has it
CPU_BINARY32 = VERIFY or os.environ.get("ARHTMODELVIEWER_METAL_CPU_BINARY32", "0") != "0"
#: launches per (kernel, "metal" | "cpu"), and why a kernel is on the CPU
LAUNCHED: collections.Counter = collections.Counter()
REASONS: dict[str, str] = {}
#: of those, the ones the translator or Metal's compiler would not have
REFUSED: dict[str, str] = {}
#: kernels on the GPU that compute in software binary64: + - * / are right, pow, exp and the like go through binary32; and slow
SOFT64: set = set()
MAX_TABLE = 1 << 20
MAPPED = 1 << 32                                       # macOS maps nothing below: a smaller number is no address


#: check.py keeps the kernels it finds wrong on this Mac in record.py's file; they run on the processor from then on
CHECK_NEW = os.environ.get("ARHTMODELVIEWER_METAL_CHECK_NEW", "0") != "0"      # the first launch of a kernel never checked: on both (off: it costs)
UNCHECKED: set = set()
_RECORD = None                                         # its kernels, once asked for


_U3 = ctypes.c_uint * 3


class NotOnMetal(Exception):
    pass


def _unchecked(name: str) -> bool:
    """Whether the accuracy check never saw this kernel; says so, once."""
    global _RECORD
    if CHECKER is not None:
        return False
    if _RECORD is None:
        d = record.load()
        _RECORD = {} if d is None else {k: v.get("status") for k, v in d["kernels"].items()}
        if d is None:
            log.warning("the GPU's accuracy check is due (%s): python -m arhtmodelviewer.metal.check", record.why_due())
    if _RECORD.get(name) == "ok":
        return False
    if name not in UNCHECKED:
        UNCHECKED.add(name)
        if _RECORD:                                    # (without a record every kernel is unchecked, and it has been said)
            log.warning("%s runs on the GPU and has not been checked there (macOS %s)", name, record.parts()["macos"])
    return True


def wanted(name: str) -> bool:
    if name in KEEP_ON_CPU or name in record.failed() or "-" + name in WANT or "none" in WANT:
        return False
    only = [w for w in WANT if w[0] != "-" and w != "all"]
    return "all" in WANT or not only or name in only


#: a kernel's whole-number arguments up to this are switches (boundary_x, moist, vorder): the launch's own values go into the text, one build for each
#: set of them met, so that no thread tests them.  A kernel with more sets than MAX_BUILDS keeps the build that reads them
SWITCH = 8 if os.environ.get("ARHTMODELVIEWER_METAL_SWITCHES", "1") != "0" else -1
MAX_BUILDS = 24


def compile_(msl: str, name: str, math: int):
    """(pipeline, threads a group may have, warp, its own threadgroup memory) or NotOnMetal with the compiler's words."""
    a, b, c = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
    L = rt.lib()
    for _ in range(2):                                                      # (another kernel's crash in Apple's compiler service takes this one's with it)
        pso = L.mr_compile(msl.encode(), name.encode(), math, ctypes.byref(a), ctypes.byref(b), ctypes.byref(c))
        if pso or b"XPC_ERROR" not in L.mr_error():
            break
    if not pso:
        raise NotOnMetal("Metal compiler: " + L.mr_error().decode(errors="replace")[:600])
    return pso, a.value, b.value, c.value


class Pipeline:
    """One compiled Metal kernel and how to pack its arguments."""

    def __init__(self, msl: str, name: str, args, sync: bool, dyn: bool = False, body: str | None = None, math: int = MATH, tail: int = 0):
        """``tail``: whole numbers the translator put after the kernel's own arguments (spill and module variables, launch()'s business)."""
        self.pso, self.max, self.width, self.static = compile_(msl, name, math)
        self.name, self.sync, self.dyn, self.body = name, sync, dyn, body or ""
        body = msl if body is None else body
        # a const pointer is only read, unless some cast in the kernel could have taken the const away
        casts = "cc_cast<" in body or re.search(r"\(\s*device\b[^()]*\*\s*\)", body) is not None
        self.args = [(kind == "ptr", ty, kind == "ptr" and not ty.startswith("cc_pp_") and (casts or not ty.lstrip().startswith("const")),
                      kind == "ptr" and (ty.startswith("cc_pp_") or re.search(r"\b(u?long|size_t|void)\b", ty) is not None)) for kind, ty, *_ in args]
        self.args = [(p, ty, w and not (t and ty.lstrip().startswith("const")), t) for p, ty, w, t in self.args]    # (the casts of a const table's rows are of what is in it)
        self.names = _names(msl)                                            # (as the kernel calls them, for verify.py)
        self.struct_align = {ty: rest[0] for _, ty, *rest in args if rest and rest[0]}         # (worked out by the translator)
        self.quick = self._layout()
        # the switches: (which argument, its name); not one the kernel writes to
        self.switches = [(i, n) for i, ((ptr, ty, *_), n) in enumerate(zip(self.args, self.names)) if not ptr and ty == "int" and f"int {n} = cc_a.{n};" in msl
                         and not re.search(rf"(?<![\w.>])(?:\+\+|--|&)\s*{n}\b|(?<![\w.>]){n}\s*(?:\+\+|--|(?:[-+*/%&|^]|<<|>>)?=(?!=))", body.replace(f"int {n} = cc_a.{n};", "").replace("&&", " "))] if SWITCH >= 0 else []
        self.builds, self._text = {}, (msl, math)
        self.struct_pointers = re.search(r"\bstruct\s+(?!cc_args\b)\w+\s*\{[^}]*\bdevice\b", body) is not None

    def switch(self, args) -> tuple:
        """The values of this launch's switches (None: a number that is none)."""
        try:
            return tuple([v if 0 <= (v := int(args[i])) <= SWITCH else None for i, _ in self.switches])
        except (TypeError, ValueError, IndexError):
            return ()                                                       # (pack() says what is wrong with them)

    def build(self, args):
        """(pipeline, threads, warp, threadgroup memory) for this launch's switches."""
        key = self.switch(args) if self.switches else ()
        b = self.builds.get(key)
        if b is None:
            b = self.pso, self.max, self.width, self.static
            if any(v is not None for v in key) and len(self.builds) < MAX_BUILDS:
                msl, math = self._text
                for (_, n), v in zip(self.switches, key):
                    if v is not None:
                        msl = msl.replace(f"int {n} = cc_a.{n};", f"constexpr int {n} = {v};")
                try:
                    b = compile_(msl, self.name, math)
                except NotOnMetal as e:
                    log.warning("%s does not compile with its switches' values in the text, and runs slower: %s", self.name, e)
            self.builds[key] = b
        return b

    def _layout(self):
        """(struct.Struct of all the arguments, its size as a ctypes array, the addresses' offsets and whether they may be written, how many) when
        every argument is an address or a plain number: launch() then has nothing to work out."""
        fmt, at, refs = "<6I", 24, []
        for is_ptr, ty, write, _ in self.args:
            n = 8 if is_ptr else SIZES.get(ty)
            if n is None or ty.startswith("cc_pp_"):
                return None
            pad = -at % n
            fmt += f"{pad}x" * (pad > 0) + ("Q" if is_ptr else f"{n}s")
            at += pad
            if is_ptr:
                refs += [at, int(write)]
            at += n
        fmt += f"{-at % 16}x"
        s = struct.Struct(fmt)
        return s, ctypes.c_char * s.size, (ctypes.c_uint * len(refs))(*refs), len(refs) // 2, [(p, 0 if p else SIZES[ty], t) for p, ty, _, t in self.args]

    def _values(self, args):
        """What the quick layout takes, or None: an argument that needs pack()."""
        if self.quick is None or len(args) != len(self.args):
            return None
        out = []
        for (is_ptr, n, table), a in zip(self.quick[4], args):
            t = type(a)
            if is_ptr:
                if t is ndarray or isinstance(a, np.ndarray):
                    if a.dtype.char in "lLqQV":
                        return None                                         # (it may be a table of addresses)
                    out.append(address(a) if a.size else 0)
                elif t is int and not table:
                    out.append(a)
                else:
                    return None
            elif t is int:
                out.append((a & (1 << 8 * n) - 1).to_bytes(n, "little"))
            elif isinstance(a, np.generic) and t is not np.void:
                out.append(a.tobytes())
            else:
                return None
        return out

    def pack(self, grid, block, args):
        """(bytes, refs, kept blocks, keep-alive) or NotOnMetal."""
        if len(args) != len(self.args):
            raise NotOnMetal(f"{len(args)} arguments for {len(self.args)} parameters")
        L = rt.lib()
        b = bytearray(struct.pack("<6I", *grid, *block))
        refs, kept, alive = [], [], []
        for (is_ptr, ty, write, table), a in zip(self.args, args):
            if is_ptr:
                arr = isinstance(a, np.ndarray)
                if arr:
                    p = address(a) if a.size else 0
                    table = ty.startswith("cc_pp_") or a.dtype.kind in "ui" and a.dtype.itemsize == 8 or a.dtype.kind == "V"
                elif a is None:
                    p = 0
                elif hasattr(a, "ptr"):
                    p = int(a.ptr)
                elif isinstance(a, (int, np.integer)) and not isinstance(a, bool):
                    p = int(a)
                else:
                    raise NotOnMetal(f"a {type(a).__name__} for a pointer")
                if p and not L.mr_owns(p):
                    raise NotOnMetal("an array outside the pool")
                if p and table:
                    write = write and not ty.lstrip().startswith("const")   # (the casts are of the addresses in it)
                    p = self._table(p, write, kept, alive, named=ty.startswith("cc_pp_"))
                b += b"\0" * (-len(b) % 8)
                if p:
                    refs.append((len(b), write))
                b += struct.pack("<Q", p)
                continue
            if isinstance(a, np.generic) or (type(a) is np.ndarray and (a.ndim == 0 or (a.size == 1 and a.dtype.kind == "V"))):
                v, dt = a.tobytes(), a.dtype
            elif isinstance(a, bool):
                v, dt = struct.pack("<?", a), None
            elif isinstance(a, int):
                v, dt = struct.pack("<Q" if a >= 1 << 63 else "<q", a), None
            elif isinstance(a, float):
                v, dt = struct.pack("<d", a), None
            else:
                raise NotOnMetal(f"a {type(a).__name__} for a {ty}")
            n = SIZES.get(ty)
            if n is None:
                if dt is None or dt.kind != "V":
                    raise NotOnMetal(f"a parameter of type {ty}")
                leaves = [(off, d) for off, d in _leaves(dt)]
                al = self.struct_align.get(ty, 8)
                b += b"\0" * (-len(b) % al)
                at = len(b)
                # words that can be an address: 8-byte fields, and all of a struct that came as bytes (rk_bookkeeping's rows of addresses)
                words = [off for off, d in leaves if d.kind in "ui" and d.itemsize == 8] if dt.names or dt.subdtype else range(0, len(v) - 7, 8) if al == 8 else ()
                for off in words:
                    q = int.from_bytes(v[off:off + 8], "little")
                    if MAPPED <= q < 1 << 47:
                        if not L.mr_owns(q):
                            raise NotOnMetal("a struct with an address outside the pool")
                        refs.append((at + off, True))
                        if q in ADDRESSED:
                            raise NotOnMetal("a struct with the address of a table of addresses")
                b += v + b"\0" * (-len(v) % al)
            else:
                b += b"\0" * (-len(b) % n)
                b += v[:n].ljust(n, b"\0")
        return b, refs, kept, alive

    def _table(self, p, write, kept, alive, deep=0, named=False):
        """Memory that may hold CPU addresses: the same with the GPU's, if it does."""
        L = rt.lib()
        n = L.mr_extent(p)
        if deep > 3:
            raise NotOnMetal("tables of tables of tables")
        if n > MAX_TABLE:
            raise NotOnMetal("a table too large to look for addresses in")
        n = n // 8
        if not n or p % 8:
            return p
        if L.mr_host(p, 0):
            rt.check()
        v = np.frombuffer((ctypes.c_char * (8 * n)).from_address(p), np.uint64)
        new, unknown = None, 0
        for i in np.flatnonzero((v >= MAPPED) & (v < 1 << 47)):
            q = int(v[i])
            if q in ADDRESSED and q != p and L.mr_owns(q):                  # a table of tables
                q = self._table(q, False, kept, alive, deep + 1)
            g = L.mr_gpu(q)
            if not g:
                unknown += 1
                continue
            if new is None:
                new = v.copy()
            new[i] = g
            kept.append(q)
        if unknown and (new is not None or named):                          # on the GPU it would write nowhere and nobody would know
            raise NotOnMetal("a table with an address outside the pool")
        if new is None:
            return p
        if write:
            raise NotOnMetal("a table of addresses the kernel may write")
        with POOL:
            t = new.copy()                                                  # freed after the launch; its block waits for the GPU
        alive.append(t)
        return address(t)

    def spills(self, shmem) -> bool:
        return self.dyn and shmem + self.static > SHARED_LIMIT

    def fits(self, grid, block, shmem, build=None):
        """The threadgroup's size, or NotOnMetal."""
        _, most, width, static = build or (self.pso, self.max, self.width, self.static)
        n = [g * k for g, k in zip(grid, block)]
        if max(n) >= 1 << 32:
            raise NotOnMetal("a grid over 32 bits")
        if not self.sync:
            return n, (max(1, min(most, 256, n[0])), 1, 1)
        if width != 32:
            raise NotOnMetal(f"warps of {width}")
        if block[0] * block[1] * block[2] > most:
            raise NotOnMetal(f"blocks of {block} (this pipeline has at most {most})")
        if shmem + static > SHARED_LIMIT:
            raise NotOnMetal("over 32 KB of shared memory")
        return n, block

    def launch(self, grid, block, args, shmem=0, spill=False, module_vars=None):
        build = self.build(args)
        n, t = self.fits(grid, block, 0 if spill else shmem, build)
        if not spill and module_vars is None and (v := self._values(args)) is not None:
            s, room, refs, nr, _ = self.quick
            b = room()
            s.pack_into(b, 0, *grid, *block, *v)
            rc = rt.lib().mr_launch(build[0], b, s.size, refs, nr, None, None, 0, _U3(*n), _U3(*t), int(shmem))
            if rc < 0:
                raise rt.MetalError(rt.lib().mr_error().decode())
            if rc:
                raise NotOnMetal("an array outside the pool")
            return
        b, refs, kept, alive = self.pack(grid, block, args)
        if spill:                                                           # one slice of device memory a block
            each = (shmem + 15) // 16 * 16
            size = each * grid[0] * grid[1] * grid[2]
            if size > SPILL_LIMIT:
                raise NotOnMetal(f"{size >> 20} MB of shared memory")
            room = gpu_placed(size, np.uint8)
            alive.append(room)
            b += b"\0" * (-len(b) % 8)
            refs.append((len(b), True))
            b += struct.pack("<QQ", address(room), each)
            shmem = 0
        if module_vars is not None:
            b += b"\0" * (-len(b) % 8)
            refs.append((len(b), True))
            b += struct.pack("<Q", address(module_vars))
        b += b"\0" * (-len(b) % 16)
        nr, nk = len(refs), len(kept)
        r = (ctypes.c_uint * (2 * nr))(*[x for ref in refs for x in ref])
        rc = rt.lib().mr_launch(build[0], (ctypes.c_char * len(b)).from_buffer(b), len(b), r, nr, (ctypes.c_void_p * nk)(*kept),
                                (ctypes.c_uint * nk)(*[1] * nk), nk, (ctypes.c_uint * 3)(*n), (ctypes.c_uint * 3)(*t), int(shmem))
        if rc < 0:
            raise rt.MetalError(rt.lib().mr_error().decode())
        if rc:
            raise NotOnMetal("an address outside the pool")
        del alive


def _names(msl) -> list:
    m = re.search(r"struct cc_args \{ metal::packed_uint3 grid, block; ([^}]*)\}", msl)
    return [w.split()[-1].strip("*&") for w in m.group(1).split(";") if w.strip()] if m else []


def _leaves(dt, at=0):
    """(offset, scalar dtype) of everything in a structured dtype."""
    if dt.subdtype:
        base, shape = dt.subdtype
        for k in range(int(np.prod(shape))):
            yield from _leaves(base, at + k * base.itemsize)
    elif dt.names:
        for n in dt.names:
            f = dt.fields[n]
            yield from _leaves(f[0], at + f[1])
    else:
        yield at, dt


class Function:
    """One kernel: ``f(grid, block, args, shared_mem=0, stream=None)`` like CuPy's Function."""

    def __init__(self, module, name: str):
        self._module, self._cpu = module, None
        self.name = self.kernel_name = name
        self.attributes = dict(DEFAULT_ATTRIBUTES)
        self.ptr = id(self)
        self._pipe, self._spilled, self._vars, self._same = None, None, None, None
        self._new = True                                                    # not launched yet
        self._tables = None                                                 # the values its text was made with, of tables the module's owner fills
        self._idle = None                                                   # which argument IDLE names
        self._first = False                                                 # this launch is a live check (CHECK_NEW)
        try:
            if not wanted(name):
                raise NotOnMetal("kept on the CPU" if name in KEEP_ON_CPU else "wrong on this Mac's GPU" if name in record.failed() else "not asked for")
            self._pipe = self._pipeline()
            if name in IDLE and IDLE[name] in self._pipe.names:
                self._idle = self._pipe.names.index(IDLE[name])
            if self._spec["globals"] is not None:
                self._vars = module._variables(name, self._spec["globals"])
            if self._spec.get("soft"):
                SOFT64.add(name)
                log.warning("%s computes in software binary64 on the GPU: slow, and its math functions are binary32", name)
        except (translate.Untranslatable, NotOnMetal) as e:
            self._pipe = None
            REASONS[name] = str(e)
            if name in record.failed():
                log.warning("%s gives wrong results on this Mac's GPU, so the processor runs it (accuracy check: %s)", name, record.failed()[name])
            elif wanted(name):                                              # nobody chose this, and it costs a zoom dearly
                REFUSED[name] = str(e)
                log.warning("%s could not be made for this Mac's GPU, so the processor runs it, slowly: %s", name, e)
            else:
                log.info("%s runs on the CPU: %s", name, e)
        if self._pipe is None:
            self.cpu()                                                      # (also says when there is no such kernel)
        _FUNC_IDS[self.ptr] = self
        if CHECKER is not None and self._pipe is not None:
            CHECKER.made(self)

    def _pipeline(self, spill=False):
        m = self._module
        tables = m.tables()
        s = self._spec = translate.spec(m.code, m.options, self.name, spill, tables)
        pipe = Pipeline(s["msl"], self.name, s["args"], s["sync"], s["dyn"], s["body"], MATH_OF.get(self.name, m.metal_math))
        self._tables = tables
        return pipe

    def _refilled(self):
        """The module's owner has changed its tables since this kernel was made: made again."""
        self._spilled = self._pipe = None                                   # (never the old values, if this fails)
        try:
            self._pipe = self._pipeline()
        except (translate.Untranslatable, NotOnMetal) as e:
            REFUSED[self.name] = str(e)
            log.warning("%s could not be made again with its module's new tables, so the processor runs it, slowly: %s", self.name, e)
            raise NotOnMetal(str(e)) from None

    def _launch(self, g, b, args, shmem):
        pipe, spill = self._pipe, self._pipe.spills(shmem)
        if spill:
            if self._spilled is None:
                try:
                    self._spilled = self._pipeline(True)
                except (translate.Untranslatable, NotOnMetal) as e:
                    raise NotOnMetal(f"over 32 KB of shared memory, and {e}") from None
            pipe = self._spilled
        pipe.launch(g, b, args, shmem, spill, self._vars)

    def cpu(self):
        if self._cpu is None:
            self._cpu = self._module._cpu_function(self.name)
        return self._cpu

    def __call__(self, grid, block, args, shared_mem=0, stream=None, enable_cooperative_groups=False):
        g, b, args = _dims(grid), _dims(block), tuple(args)
        if min(g) < 1 or min(b) < 1:
            return
        if self._pipe is not None:
            if self._idle is not None and CHECKER is None and not VERIFY and len(args) > self._idle and isinstance(args[self._idle], (float, np.floating)) and args[self._idle] == 0:
                LAUNCHED[self.name, "idle"] += 1
                return
            self._args = args if CHECKER is not None else None              # (check.py asks which build it is)
            if self._new:
                self._new = False
                self._first = _unchecked(self.name) and CHECK_NEW and self._vars is None
            try:
                if self._tables and self._tables != self._module.tables():
                    self._refilled()
                (self._verify if VERIFY or self._first or CHECKER is not None and CHECKER.due(self) else self._launch)(g, b, args, int(shared_mem or 0))
                LAUNCHED[self.name, "metal"] += 1
                return
            except NotOnMetal as e:
                if self._vars is not None:                                  # the CPU's build has variables of its own
                    raise rt.MetalError(f"{self.name} uses variables its module's kernels share on the GPU, and this launch cannot go there: {e}") from None
                if self.name not in REASONS:
                    log.info("%s: a launch on the CPU: %s", self.name, e)
                REASONS[self.name] = str(e)
        self._on_cpu(g, b, args, shared_mem)

    def _on_cpu(self, g, b, args, shared_mem):
        f = self.cpu()
        # an array's own block; anything else may hold an address of any
        if all(type(a) is ndarray and a.dtype.kind not in "uiV" or isinstance(a, (np.generic, int, float)) and not (
                isinstance(a, (int, np.integer)) and int(a) >= 1 << 32) and not isinstance(a, np.void) or
                type(a) is ndarray and a.dtype.itemsize < 8 and a.dtype.kind != "V" for a in args):
            for a in args:
                if type(a) is ndarray:
                    host(a, True)
        else:
            rt.sync()
        LAUNCHED[self.name, "cpu"] += 1
        f(g, b, args, shared_mem)

    def give_up(self, why):
        """From here on the processor runs this kernel."""
        log.warning("%s gives wrong results on this Mac's GPU, so the processor runs it from now on (%s)", self.name, why)
        REASONS[self.name] = "wrong on this Mac's GPU"
        self._pipe = None

    def same_text(self):
        """The CPU's build of the binary32 text the GPU's was made from, whatever this module's own CPU build is made of."""
        tables = self._module.tables()
        if self._same is None or self._same[0] != tables:                   # (or filled since)
            self._same = tables, self._module._cpu_function(self.name, True)
        return self._same[1]

    def _verify(self, g, b, args, shmem):
        from .verify import both, verdict
        r = both(self, g, b, args, shmem, CHECKER is not None or self._first)
        if r["gpu_error"] and (CHECKER is not None or self._first):         # once can be another program's doing; the memory is the processor's again
            rt.GAVE_UP = None
            r = both(self, g, b, args, shmem, True)
            if r["gpu_error"] and self._first:
                raise rt.MetalError(r["gpu_error"])
        if self._first:
            self._first, why = False, verdict(r)
            record.add(self.name, why)
            if why:
                self.give_up(why)
            return
        if r["gpu_error"] and CHECKER is None:
            raise rt.MetalError(r["gpu_error"])
        v = VERIFIED.setdefault(self.name, dict(launches=0, max_rel=0.0, rms_rel=0.0, nan_mismatch=0, other_mismatch=0, fields={}))
        v["launches"] += 1
        v["other_mismatch"] += r["outside"]
        for n, e in r["fields"].items():
            if e:
                v["max_rel"], v["rms_rel"] = max(v["max_rel"], e["peak"]), max(v["rms_rel"], e["rms"])
                v["nan_mismatch"] += e["nans"]
                v["other_mismatch"] += e["ints"]
                w = v["fields"].setdefault(n, dict(e))
                w.update({k: max(w[k], x) for k, x in e.items() if k in w and not isinstance(x, dict)})
        if CHECKER is not None:
            CHECKER.result(self, r)

    def __getattr__(self, name):
        attrs = self.__dict__.get("attributes", {})
        if name in attrs:
            return attrs[name]
        raise AttributeError(name)

    def __setattr__(self, name, value):
        if name in DEFAULT_ATTRIBUTES and "attributes" in self.__dict__:
            self.attributes[name] = value
        else:
            object.__setattr__(self, name, value)


class RawModule(_cpu.RawModule):
    metal_math = MATH

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self._mine, self._lock, self._shared, self._image32, self._filled, self._sizes = {}, threading.RLock(), None, None, None, None

    def compile(self, log_stream=None):                                     # (each kernel compiles when it is asked for)
        return self

    @property
    def filled(self) -> bool:
        """Whether this module has tables that its owner fills (get_global).  They are in the processor's build of the text as it is; the GPU's text has their values written in."""
        if self._filled is None:
            self._filled = _cpu._TABLE.search(_cpu._strip_comments(self.code)) is not None
        return self._filled

    def get_global(self, name):
        with self._lock:
            _cpu.RawModule.compile(self)
            return super().get_global(name)

    def tables(self) -> dict:
        """{name: (struct code, bytes)} of the tables the owner fills, as they are now."""
        if not self.filled:
            return {}
        with self._lock:
            if self._sizes is None:
                _cpu.RawModule.compile(self)
                self._sizes = [(k, c, struct.calcsize(c) * n, self._image.table(k)) for k, (c, n) in translate.table_sizes(_cpu._strip_comments(self.code)).items()]
            return {k: (c, ctypes.string_at(at, n)) for k, c, n, at in self._sizes}

    def _cpu_function(self, name, same_text=False):
        with self._lock:
            if self.filled and same_text and not CPU_BINARY32:
                text = translate.with_tables(translate.source_for(self.code, self.options), self.tables())
                return _cpu.Function(_cpu._Image(text, self.options, what=_cpu._describe(self.code)), name, self._ftz)
            if self.filled:
                _cpu.RawModule.compile(self)
                return _cpu.Function(self._image, name, self._ftz)
            if same_text and not CPU_BINARY32:
                if self._image32 is None:
                    self._image32 = _cpu._Image(translate.source_for(self.code, self.options), self.options, what=_cpu._describe(self.code))
                return _cpu.Function(self._image32, name, self._ftz)
            if CPU_BINARY32 and self._image is None:                        # (self.code stays: the GPU's text is made from it)
                self._image = _cpu._Image(translate.source_for(self.code, self.options), self.options, what=_cpu._describe(self.code))
            _cpu.RawModule.compile(self)
            return _cpu.Function(self._image, name, self._ftz)

    def _variables(self, name, first):
        """The block of the variables this module's kernels write and read (one a module, at their first values), once all that use them
        can run on the GPU; otherwise they all stay on the CPU, which has its own."""
        if self._shared is None:
            self._shared = "none"
            for k in translate.globals_users(self.code, self.options):
                if not wanted(k):
                    self._shared = f"shares variables with {k}, which is kept on the CPU"
                    break
                try:
                    s = translate.spec(self.code, self.options, k, False, self.tables())
                    Pipeline(s["msl"], k, s["args"], s["sync"], s["dyn"], s["body"], MATH_OF.get(k, self.metal_math))
                except (translate.Untranslatable, NotOnMetal) as e:
                    self._shared = f"shares variables with {k}, which cannot: {e}"
                    break
            else:
                with POOL:
                    self._shared = np.frombuffer(bytes.fromhex(first), np.uint8).copy().view(ndarray)
        if isinstance(self._shared, str):
            raise NotOnMetal(self._shared)
        return self._shared

    def get_function(self, name):
        name = self._names.get(name, name)
        with self._lock:
            f = self._mine.get(name)
            if f is None:
                f = self._mine[name] = Function(self, name)
            return f


class RawKernel(_cpu.RawKernel):
    def __init__(self, code, name, options=(), **kw):
        super().__init__(code, name, options, **kw)
        self._module = RawModule(code=code, options=self.options)


class Module:
    """cupy.cuda.function.Module: ``load(image)`` then ``get_function(name)``."""

    def __init__(self):
        self._module, self._image = None, None

    def load(self, image):
        image = image.encode() if isinstance(image, str) else bytes(image)
        if not image.startswith(IMAGE_MAGIC):
            raise ValueError("the Metal backend can only load images from its own compile_using_nvrtc")
        head, _, src = image[len(IMAGE_MAGIC):].partition(b"\n")
        self._image = image
        self._module = RawModule(code=src.decode("utf-8"), options=json.loads(head)["options"])
        _, ftz = _cpu._compile_options(self._module.options)
        self._module._ftz = bool(ftz)                                       # (NVRTC's own default, unlike CuPy's RawModule)

    def load_file(self, path):
        self.load(Path(path).read_bytes())

    def get_function(self, name):
        return self._module.get_function(name)

    def get_global_var(self, name):
        return self._module.get_global(name).ptr

    get_global = get_global_var


class ElementwiseKernel(_cpu.ElementwiseKernel):
    """On the GPU as one generated CUDA kernel, translated like any other, when the CPU would have to wait for its arrays or they are large;
    else (binary64, strided raw arrays, small and idle ones) the CPU backend's, over the same memory."""
    GPU_ALONE = 1 << 14

    def __call__(self, *args, size=None, block_size=None, stream=None):
        if len(args) in (self.nin, self.nargs) and wanted(self.name):
            try:
                return self._on_gpu(list(args) + [None] * (self.nargs - len(args)), size)
            except NotOnMetal as e:
                if self.name not in REASONS:
                    log.info("%s (elementwise): a launch on the CPU: %s", self.name, e)
                REASONS[self.name] = str(e)
        for k, a in enumerate(args):                                        # (a raw input may be written)
            _touch(a, k >= self.nin or self.in_params[k][2])
        LAUNCHED[self.name, "cpu"] += 1
        with POOL:
            r = super().__call__(*args, size=size, block_size=block_size, stream=stream)
        return r if any(a is r for a in args) else wrap(r)

    def _on_gpu(self, args, size):
        params = self.in_params + self.out_params
        if "double" in self.operation or "double" in (self.preamble or "") or "double" in (self.loop_prep or ""):
            raise NotOnMetal("binary64 arithmetic")
        types = self._resolve(args)
        dts = [np.dtype(t) if _cpu._is_dtype(t) else types[t] for t, _, _ in params]
        if any(d.name not in _cpu._CTYPES or d.kind == "f" and d.itemsize == 8 or d.kind == "c" for d in dts):
            raise NotOnMetal("binary64 arrays")
        try:
            shapes = [a.shape for (_, _, raw), a in zip(params, args) if not raw and isinstance(a, np.ndarray)]
            shape = np.broadcast_shapes(*shapes) if shapes else (() if size is None else (int(size),))
        except ValueError:
            raise NotOnMetal("shapes") from None                            # (the CPU's says what is wrong)
        n = int(size) if size is not None else int(np.prod(shape, dtype=np.int64))
        L = rt.lib()
        if n < 1 or n >= 1 << 31 or n < self.GPU_ALONE and not any(
                isinstance(a, np.ndarray) and a.size and L.mr_busy(address(a), k >= self.nin) for k, a in enumerate(args)):
            raise NotOnMetal("small, and nothing to wait for")
        sig, give = [], [np.int64(n), *(np.int64(s) for s in shape)]
        for k, ((typ, name, raw), a, dt) in enumerate(zip(params, args, dts)):
            if a is None:
                if raw or k < self.nin:
                    raise NotOnMetal("a missing array")
                a = args[k] = gpu_placed(shape, dt)
            if raw or isinstance(a, np.ndarray):
                if not isinstance(a, np.ndarray) or a.dtype != dt or k >= self.nin and not raw and a.shape != shape:
                    raise NotOnMetal("an array of another type or shape")
                if raw and not a.flags.c_contiguous:
                    raise NotOnMetal("a strided raw array")
                give.append(a)
                if raw or a.shape == shape and a.flags.c_contiguous:
                    sig.append("raw" if raw else "arr")
                    continue
                sig.append("gen")
                st = np.broadcast_to(a.view(np.ndarray), shape).strides
                if any(s % a.itemsize for s in st):
                    raise NotOnMetal("unaligned strides")
                give += [np.int64(s // a.itemsize) for s in st]
            else:
                sig.append("val")
                give.append(np.asarray(a, dtype=dt)[()])
        key = (tuple(sig), tuple(d.name for d in dts), len(shape))
        f = self.__dict__.setdefault("_metal", {}).get(key)
        if f is None:
            f = self._metal[key] = RawModule(code=self._source(params, sig, dts, types, len(shape)), options=self.options).get_function(self.fname)
        if f._pipe is None:
            raise NotOnMetal(REASONS.get(self.fname, "not translated"))
        f(((n + 255) // 256,), (256,), give)
        outs = args[self.nin:]
        return None if self.no_return else outs[0] if self.nout == 1 and not self.return_tuple else tuple(outs)

    @property
    def fname(self):
        return re.sub(r"\W", "_", self.name)

    def _source(self, params, sig, dts, types, ndim):
        """The kernel written out as CUDA (after agent_mk_app/oracle.py)."""
        ct = _cpu._CTYPES
        P, once = ["long long __n"] + [f"long long __d{d}" for d in range(ndim)], []
        idx = "int __r = (int)i; " + " ".join(f"const int __c{d} = __r % (int)__d{d}; __r /= (int)__d{d};" for d in reversed(range(ndim))) if "gen" in sig else ""      # (n < 2^31)
        for k, ((typ, name, raw), s, dt) in enumerate(zip(params, sig, dts)):
            c, out = ct[dt.name], k >= self.nin
            if s == "raw":
                P.append(f"{'' if out else 'const '}{c}* {name}")
            elif s == "val":
                P.append(f"{c} {name}")
            else:
                P.append(f"{'' if out else 'const '}{c}* __p{k}")
                e = "i"
                if s == "gen":
                    P += [f"long long __s{k}_{d}" for d in range(ndim)]
                    e = " + ".join(f"__c{d} * __s{k}_{d}" for d in range(ndim)) or "0"
                once.append(f"__cc_dref {c}& {name} = __p{k}[{e}];" if out else f"const {c} {name} = __p{k}[{e}];")
        tv = "".join(f"typedef {ct[np.dtype(d).name]} {t};\n" for t, d in types.items())
        return (f"#ifdef __global__\n#define __cc_dref\n#endif\n{tv}{self.preamble or ''}\nextern \"C\" __global__ void {self.fname}({', '.join(P)}) {{\n"
                f" const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= __n) return;\n {idx} {' '.join(once)} {self.loop_prep or ''}\n"
                f" {{ {self.operation}; }} {self.after_loop or ''}\n}}\n")


def report() -> str:
    """What ran where, for the log."""
    on = {k for k, w in LAUNCHED if w == "metal"}
    off = {k: n for (k, w), n in LAUNCHED.items() if w == "cpu"}
    return "\n".join([f"{len(on)} kernels on the GPU, {len(off)} on the CPU; {rt.stats()}"] +
                     ([f"  software binary64: {', '.join(sorted(SOFT64))}"] if SOFT64 else []) +
                     ([f"  never checked: {', '.join(sorted(UNCHECKED))}"] if UNCHECKED else []) +
                     [f"  {k} x{n}: {REASONS.get(k, '')[:160]}" for k, n in sorted(off.items(), key=lambda x: -x[1])])


class ReductionKernel(_cpu.ReductionKernel):
    _MAP = ElementwiseKernel
