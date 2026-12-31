"""CUDA kernels on the CPU: CuPy's kernel API (RawModule, RawKernel, the driver Module ArWen's
direct-NVRTC route loads, ElementwiseKernel) over C++ compiled from the unchanged CUDA source.

A module's source gets ``runtime/cuda_cpu.h`` in front (CUDA's device language as C++) and one
``CUDACPU_EXPORT(kernel, fibers)`` line per ``__global__`` function at the end, and clang (the
``ziglang`` wheel) builds it into a DLL, cached by content in ``runtime/cache/cpu-kernels``.  A
launch packs the arguments the way ``cuLaunchKernel`` takes them (a pointer to each argument's
bytes) and the DLL runs the grid's blocks on the shared thread pool (``cudacpu_rt.dll``).

Arithmetic: always ``-ffp-contract=off`` (no fused multiply-adds; NVRTC fuses where it likes, so
GPU and CPU agree to rounding, not bit for bit) and flush-to-zero exactly where NVRTC would
(CuPy's RawModule / ElementwiseKernel add ``-ftz=true``; the direct route and ``--ftz=false``
keep subnormals).
"""
from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import json
import logging
import os
import platform
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from . import CACHE, PROJECT, RUNTIME, apple_clang, threads

log = logging.getLogger(__name__)

IMAGE_MAGIC = b"CUDACPU-IMAGE-1\n"
#: bump when the CUDA -> C++ translation or the kernel scan changes (part of every cache key)
TRANSLATOR = "3"
_HEADER = RUNTIME / "cuda_cpu.h"
_RT_SOURCE = RUNTIME / ("cudacpu_rt.cpp" if os.name == "nt" else "cudacpu_rt_posix.cpp")
_LOCK = threading.RLock()
_COMPILES = threading.local()


class CompileError(RuntimeError):
    pass


# ------------------------------------------------------------------ the compiler
def _zig_env() -> dict:
    env = dict(os.environ)
    zc = str(PROJECT / "runtime" / "cache" / "zig")
    env.setdefault("ZIG_GLOBAL_CACHE_DIR", zc)
    env.setdefault("ZIG_LOCAL_CACHE_DIR", zc)
    return env


def _march() -> str:
    return os.environ.get("ARHTMODELVIEWER_CPU_MARCH", "native")


def _cxx() -> list[str]:
    """The C++ compiler's command: the ``ziglang`` wheel, or on a Mac without it Apple's own clang."""
    if importlib.util.find_spec("ziglang") is not None:
        return [sys.executable, "-m", "ziglang", "c++"]
    if apple_clang():
        return ["/usr/bin/clang++"]
    raise CompileError("the CPU backend needs a C++ compiler: "
                       + ("Apple's command line tools (xcode-select --install) or " if sys.platform == "darwin" else "")
                       + f"the 'ziglang' package ({sys.executable} -m pip install ziglang==0.16.0)")


def _machine_flags() -> list[str]:
    arm = platform.machine().lower() in ("arm64", "aarch64")
    return [f"-mcpu={_march()}" if arm else f"-march={_march()}"] + ([] if os.name == "nt" else ["-fdeclspec"])


_COMPILER_ID = None
#: what NVRTC defines for device code (cuda_cpu.h defines the same after the C++ headers)
_CUDA_PRELUDE = "#define __CUDACC__ 1\n#define __CUDACC_RTC__ 1\n#define __CUDA_ARCH__ 860\n"


def _compiler_id() -> str:
    """The compiler's version plus this file's and the header's contents: part of every cache key."""
    global _COMPILER_ID
    if _COMPILER_ID is None:
        cxx = _cxx()
        ask = cxx[:-1] + ["version"] if "ziglang" in cxx else cxx + ["--version"]
        out = subprocess.run(ask, capture_output=True, text=True, env=_zig_env())
        h = hashlib.sha256()
        h.update(out.stdout.strip().encode())
        h.update(_HEADER.read_bytes())
        h.update(TRANSLATOR.encode())
        h.update(_march().encode())
        _COMPILER_ID = h.hexdigest()[:16]
    return _COMPILER_ID


def _clang(args: list[str], what: str, timeout: float = 1800.0) -> subprocess.CompletedProcess:
    cmd = _cxx() + args
    r = subprocess.run(cmd, capture_output=True, text=True, env=_zig_env(), timeout=timeout)
    if r.returncode != 0:
        msg = "\n".join(l for l in r.stderr.splitlines() if "error" in l)[:4000] or r.stderr[-4000:]
        raise CompileError(f"compiling {what} for the CPU failed:\n{msg}")
    return r


def _build_dll(source: str, key: str, what: str, extra: list[str]) -> Path:
    """Compile ``source`` (complete C++) into ``CACHE/<key>.dll`` unless it is there already.
    Another process building the same key is waited for."""
    CACHE.mkdir(parents=True, exist_ok=True)
    dll = CACHE / f"{key}.dll"
    if dll.exists():
        return dll
    lock = CACHE / f"{key}.lock"
    t0 = time.time()
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            break
        except FileExistsError:
            if dll.exists():
                return dll
            try:
                if time.time() - lock.stat().st_mtime > 1800:
                    lock.unlink()
                    continue
            except FileNotFoundError:
                continue
            time.sleep(0.25)
    try:
        if dll.exists():
            return dll
        with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
            src = Path(tmp) / "module.cpp"
            src.write_text(source, encoding="utf-8")
            out = Path(tmp) / "module.dll"
            started = time.time()
            _clang(["-std=c++17", "-O2", *_machine_flags(), "-ffp-contract=off", "-fno-math-errno",
                    "-w", "-shared", f"-I{RUNTIME}"] + extra + [str(src), "-o", str(out)], what)
            os.replace(out, dll)
            log.info("compiled %s for the CPU in %.1f s", what, time.time() - started)
            n = getattr(_COMPILES, "n", 0)
            _COMPILES.n = n + 1
        return dll
    finally:
        try:
            lock.unlink()
        except FileNotFoundError:
            pass
        if time.time() - t0 > 600:
            log.warning("waited %.0f s for %s", time.time() - t0, what)


# ------------------------------------------------------------------ the thread pool
_RT = None
_PARALLEL = None
_THREADS = 1


def runtime():
    """The process's thread-pool DLL (built once per machine)."""
    global _RT, _PARALLEL, _THREADS
    with _LOCK:
        if _RT is None:
            src = _RT_SOURCE.read_text(encoding="utf-8")
            key = "rt-" + hashlib.sha256((_compiler_id() + src).encode()).hexdigest()[:24]
            path = _build_dll(src, key, "the CPU thread pool", [])
            lib = ctypes.CDLL(str(path))
            lib.cc_rt_init.argtypes = [ctypes.c_int]
            lib.cc_rt_init.restype = ctypes.c_int
            lib.cc_rt_parallel.argtypes = [ctypes.c_longlong, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_longlong]
            lib.cc_rt_parallel.restype = None
            _THREADS = lib.cc_rt_init(threads())
            _PARALLEL = ctypes.cast(lib.cc_rt_parallel, ctypes.c_void_p).value
            _RT = lib
        return _RT


# ------------------------------------------------------------------ CUDA source -> C++
_ASM_OPS = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
_ASM_RN = re.compile(r'asm\s*(?:volatile\s*)?\(\s*"(add|sub|mul|div)\.rn\.f(32|64)\s+%0\s*,\s*%1\s*,\s*%2\s*;"\s*'
                     r':\s*"=[fd]"\s*\(\s*(\w+)\s*\)\s*:\s*"[fd]"\s*\(\s*([^()]+?)\s*\)\s*,\s*"[fd]"\s*\(\s*([^()]+?)\s*\)\s*\)')
#: MYNN's comparisons, in PTX so that numbers next to nothing are not taken as zero: plain C++ does not
_TESTS = dict(eq="{0} == {1}", ne="({0} < {1} || {0} > {1})", lt="{0} < {1}", le="{0} <= {1}", gt="{0} > {1}", ge="{0} >= {1}")      # (each false beside a NaN)
_ASM_TEST = re.compile(r'asm\s*\(\s*"\{ \.reg \.pred (%*\w+); setp\.(eq|ne|lt|le|gt|ge)\.f32 \1,\s*%1,\s*%2; selp\.u32 %0,\s*1,\s*0,\s*(?:"\s*")?\1; \}"\s*'
                       r':\s*"=r"\s*\(\s*(\w+)\s*\)\s*:\s*"f"\s*\(\s*(\w+)\s*\)\s*,\s*"f"\s*\(\s*(\w+)\s*\)\s*\)')
_ASM_TRAP = re.compile(r'\basm\s*(?:volatile\s*)?\(\s*"trap;"\s*\)')                       # (a native STOP)
_EXTERN_SHARED = re.compile(r"extern\s+__shared__\s+(?:__align__\s*\(\s*\d+\s*\)\s+)?"
                            r"((?:unsigned\s+|signed\s+|const\s+)*[A-Za-z_]\w*)\s+(?:__align__\s*\(\s*\d+\s*\)\s+)?"
                            r"([A-Za-z_]\w*)\s*\[\s*\]\s*;")
_GLOBAL_FN = re.compile(r"__global__\s+(?:__launch_bounds__\s*\([^()]*\)\s*)?(?:static\s+|inline\s+)*void\s+"
                        r"(?:__launch_bounds__\s*\([^()]*\)\s*)?([A-Za-z_]\w*)\s*\(")
_SYNC = re.compile(r"\b(__syncthreads|__syncthreads_count|__syncthreads_or|__syncthreads_and|__syncwarp|__shfl\w*_sync|__ballot_sync|__any_sync|__all_sync)\b")
_FN_DEF = re.compile(r"([A-Za-z_]\w*)\s*\([^;{}]*\)\s*(?:const\s*)?\{")
#: a default argument with braces (``const T topo = YsuTopo<>{}``), which hides its function from _FN_DEF: ArWen's YSU then ran
#: with a stale thread index and left most columns unwritten
_BRACED_DEFAULT = re.compile(r"=\s*[A-Za-z_][\w:]*\s*(?:<[^<>;{}]*>)?\s*\{\s*\}(?=\s*[,)])")
#: kernels whose warp exchange is an optimisation with an exact per-lane fallback (ArWen's
#: positive-definite advection evaluates a warp edge's neighbour itself), so lanes may run alone
_LANE_SAFE = {"pd_flux_limit", "pd_limit_fluxes"}
if os.name != "nt":                          # the same kernel under ArWen 3.1's name (the same fallback; not yet tried on Windows)
    _LANE_SAFE |= {"pd_renorm_apply"}


#: a module's tables without values: its owner fills them through get_global (Noah-MP's constants)
_TABLE = re.compile(r"__constant__\s+(?:const\s+)?(?:\w+\s+)+?(\w+)\s*(?:\[[^\]=;]*\]\s*)*;")


#: ArWen's legacy RRTMG starts only if its rp_max gives the bits of the host's NumPy.  Of +0 and -0 the kernel's text gives the
#: second, as NumPy does on x64; NumPy on ARM gives +0, as fmaxf does there (the NaNs are taken before it)
_RP_MAX = re.compile(r"(\bfloat rp_max\(float a, float b\) \{\s*return isnan\(a\) \? a : \(isnan\(b\) \? b : )\(a > b \? a : b\)")


_RESPELLED = re.compile(r"(?m)^#undef __global__\r?\n#define __global__ __device__\r?\n(.*?)^#undef __global__\r?\n#define __global__ __location__\(global\)\r?\n", re.S)


def one_meaning(code: str) -> str:
    """ArWen compiles RUC's kernels a second time, as functions a fused kernel calls, by giving ``__global__`` another meaning for a stretch.
    What reads the text here looks for the word, so that stretch says ``__device__`` instead."""
    if "#define __global__ __device__" not in code:
        return code
    return _RESPELLED.sub(lambda m: re.sub(r"\b__global__\b", "__device__", m.group(1)), code)


def instantiated(code: str, expressions) -> tuple[str, dict[str, str]]:
    """A module whose kernels are templates over one whole number (MYNN's mixing of N species at a time) as one with a plain kernel for each
    ``name<n>`` asked for: (the text, {expression: its kernel})."""
    names, wanted = {}, {}
    for e in expressions:
        m = re.fullmatch(r"\s*(\w+)\s*<\s*(\d+)\s*>\s*", e)
        if not m:
            raise NotImplementedError(f"the CPU backend does not instantiate {e!r}")
        names[e] = f"{m.group(1)}_of_{m.group(2)}"
        wanted.setdefault(m.group(1), []).append(m.group(2))
    for name, counts in wanted.items():
        found = list(re.finditer(rf"template\s*<\s*int\s+(\w+)\s*>\s*(?=__global__\s+void\s+{name}\s*\()", code))
        if len(found) != 1:
            raise NotImplementedError(f"the CPU backend does not instantiate templated kernels like {name}")
        m = found[0]
        i = code.index("{", m.end())
        depth, j = 0, i
        while True:
            depth += (code[j] == "{") - (code[j] == "}")
            j += 1
            if not depth:
                break
        text = _strip_comments(code[m.end():j])
        if text.count("{") != text.count("}"):
            raise NotImplementedError(f"the CPU backend does not instantiate templated kernels like {name}")
        copies = [re.sub(rf"\b{m.group(1)}\b", n, re.sub(rf"\b{name}\b", f"{name}_of_{n}", text, count=1)) for n in dict.fromkeys(counts)]
        code = code[:m.start()] + "\n".join('extern "C" ' + c for c in copies) + code[j:]
    return code, names


def _cpp_source(code: str) -> str:
    """The CUDA source as C++ for cuda_cpu.h (inline PTX and extern shared rewritten)."""
    code = _ASM_RN.sub(lambda m: f"{m.group(3)} = ({m.group(4)}) {_ASM_OPS[m.group(1)]} ({m.group(5)})", code)
    code = _ASM_TEST.sub(lambda m: f"{m.group(3)} = {_TESTS[m.group(2)].format(m.group(4), m.group(5))} ? 1u : 0u", code)
    code = _ASM_TRAP.sub("__trap()", code)
    if re.search(r"\basm\s*(?:volatile\s*)?\(", code) and re.search(r"\basm\s*(?:volatile\s*)?\(", _strip_comments(code)):
        bad = re.search(r"\basm\s*(?:volatile\s*)?\([^;]*;", _strip_comments(code)).group(0)
        raise CompileError(f"inline PTX the CPU backend does not translate: {bad[:200]}")
    code = _EXTERN_SHARED.sub(lambda m: f"{m.group(1)}* {m.group(2)} = ({m.group(1)}*)__cc_dyn_smem();", code)
    if platform.machine().lower() in ("arm64", "aarch64"):
        code = _RP_MAX.sub(r"\1fmaxf(a, b)", code)
    return code


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def _bodies(text: str) -> dict[str, list[str]]:
    """name -> bodies of every function defined at file scope (brace matched)."""
    out: dict[str, list[str]] = {}
    depth = 0
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c == "{":
            if depth == 0:
                head = text[max(0, i - 4000):i + 1]
                m = None
                for m in _FN_DEF.finditer(head):
                    pass
                start = i
                d = 0
                j = i
                while j < n:
                    if text[j] == "{":
                        d += 1
                    elif text[j] == "}":
                        d -= 1
                        if d == 0:
                            break
                    j += 1
                if m is not None and m.end() == len(head):
                    out.setdefault(m.group(1), []).append(text[start:j + 1])
                elif m is None or m.end() != len(head):
                    # a namespace / extern "C" block / struct: look inside it
                    inner = _bodies(text[start + 1:j])
                    for k, v in inner.items():
                        out.setdefault(k, []).extend(v)
                i = j + 1
                continue
        i += 1
    return out


def _preprocessed(code: str, options: tuple) -> str:
    defines = [o for o in options if o.startswith("-D")]
    includes = [o for o in options if o.startswith("-I")]
    r = subprocess.run([*_cxx(), "-std=c++17", "-E", "-P", "-x", "c++",
                        "-D__launch_bounds__(...)=", "-D__align__(n)=", "-w",
                        *defines, *includes, "-"],
                       input=_CUDA_PRELUDE + code, capture_output=True, text=True, env=_zig_env())
    pre = r.stdout if r.returncode == 0 and r.stdout.strip() else _strip_comments(code)
    return pre if os.name == "nt" else _BRACED_DEFAULT.sub("", pre)      # (only read for the functions in it)


def _reaching(bodies: dict[str, list[str]], what: re.Pattern) -> set[str]:
    """The functions that match ``what``, or call one that does."""
    found = {f for f, bs in bodies.items() if any(what.search(b) for b in bs)}
    changed = True
    while changed:
        changed = False
        for f, bs in bodies.items():
            if f in found:
                continue
            calls = re.compile(r"\b(" + "|".join(map(re.escape, found)) + r")\s*(?:<[^;{}()]*>\s*)?\(")
            if found and any(calls.search(b) for b in bs):
                found.add(f)
                changed = True
    return found


#: what reads the running thread's index from the thread-locals: a name of an index in a function that is not a kernel (a
#: kernel has them as parameters), or the header's lane functions anywhere
_INDEX = re.compile(r"\b(threadIdx|blockIdx|blockDim|gridDim)\b")
_LANE = re.compile(r"\b(__shfl\w*|__ballot\w*|__any_sync|__all_sync|__activemask|__syncthreads\w*|__syncwarp)\b")


def _index_readers(pre: str, names) -> set[str]:
    """Kernels for which the thread-local index has to be kept up to date, those whose text was not found included."""
    bodies = _bodies(pre)
    # (a name with two bodies is a kernel's and a helper's: _shared_names)
    helpers = _reaching({f: bs for f, bs in bodies.items() if f not in names or len(bs) > 1}, _INDEX)
    calls = re.compile(r"\b(" + "|".join(map(re.escape, helpers)) + r")\b") if helpers else None
    lanes = _reaching(bodies, _LANE)
    return {k for k in names if k not in bodies or k in lanes or (calls and any(calls.search(b) for b in bodies[k]))}


_KERNEL_HEAD = re.compile(_GLOBAL_FN.pattern + r"(?!\s*(?:void\s*)?\))")


def _indexed(cpp: str) -> str:
    """Every kernel with the indices as its first parameters (cuda_cpu.h's __CC_IDX)."""
    return _KERNEL_HEAD.sub(lambda m: m.group(0) + "__CC_IDX ", cpp)


def _shared_names(pre: str, names) -> list[str]:
    """Kernels that share their name with a function they may call (ArWen's hail-aware Thompson: thompson_aa_hail_graupel_entry).
    CUDA tells the two apart by their parameters; ``&name`` in an export line cannot."""
    if not names:
        return []
    found = re.findall(r"\b(" + "|".join(map(re.escape, names)) + r")\s*\([^;{}]*\)\s*\{", pre)
    return [k for k in names if found.count(k) > 1]


def _own_name(k: str) -> str:
    return k + "__cc_kernel"


def _renamed(cpp: str, shared: list[str]) -> str:
    """Those kernels under a name of their own (nothing in CUDA can call a kernel, so no other text changes)."""
    return _GLOBAL_FN.sub(lambda m: m.group(0)[:m.start(1) - m.start()] + _own_name(m.group(1)) + m.group(0)[m.end(1) - m.start():]
                          if m.group(1) in shared else m.group(0), cpp)


def _kernels(code: str, options: tuple, pre: str | None = None) -> dict[str, bool]:
    """``__global__`` functions of the module (after preprocessing) -> whether a launch has to
    run its block's threads as fibers (it, or a function it calls, waits for the block)."""
    if pre is None:
        pre = _preprocessed(code, options)
    names = []
    for m in _GLOBAL_FN.finditer(pre):
        head = pre[max(0, m.start() - 300):m.start()]
        if re.search(r"template\s*<[^;{}]*>\s*(?:static\s+)?(?:extern\s+\"C\"\s+)?$", head):
            continue
        if m.group(1) not in names:
            names.append(m.group(1))
    if not names:
        return {}
    if not _SYNC.search(pre):
        return {k: False for k in names}
    bodies = _bodies(pre)
    syncing = _reaching(bodies, _SYNC) or set(bodies)      # (a barrier in no function that was found: be safe)
    out = {}
    for k in names:
        if k in _LANE_SAFE:
            out[k] = False
        elif k not in bodies:
            out[k] = True                       # not found: be safe
        else:
            out[k] = k in syncing
    return out


def _compile_options(options) -> tuple[list[str], bool | None]:
    """clang flags from NVRTC options, and the -ftz setting they ask for (None: not given)."""
    flags: list[str] = []
    ftz = None
    opts = list(options or ())
    i = 0
    while i < len(opts):
        o = str(opts[i])
        if o in ("-D", "--define-macro", "-I", "--include-path") and i + 1 < len(opts):
            flags.append(("-D" if o in ("-D", "--define-macro") else "-I") + str(opts[i + 1]))
            i += 2
            continue
        if o.startswith("--define-macro="):
            flags.append("-D" + o.split("=", 1)[1])
        elif o.startswith("-D") or o.startswith("-I"):
            flags.append(o)
        elif o.startswith("--include-path="):
            flags.append("-I" + o.split("=", 1)[1])
        elif re.fullmatch(r"-{1,2}ftz=(true|false)", o):
            ftz = o.endswith("true")
        elif o in ("--use_fast_math", "-use_fast_math"):
            ftz = True if ftz is None else ftz
        i += 1
    return flags, ftz


class _Image:
    """A compiled module: the DLL, its launch functions and which need fibers."""

    def __init__(self, code: str, options=(), what: str = "a kernel module"):
        flags, _ = _compile_options(options)
        code = one_meaning(code)
        cpp = _cpp_source(code)
        key_src = "\n".join([_compiler_id(), " ".join(flags), cpp])
        if os.name != "nt":
            key_src += "\nindexed 1 " + " ".join(sorted(_LANE_SAFE))     # (what the text above does not show)
            if _BRACED_DEFAULT.search(code):
                key_src += "\nbraced defaults 1"
        tables = _TABLE.search(_strip_comments(code)) is not None
        if tables:
            key_src += "\ntables 1"
        key = hashlib.sha256(key_src.encode("utf-8")).hexdigest()[:32]
        meta = CACHE / f"{key}.json"
        kern = None
        if meta.exists() and (CACHE / f"{key}.dll").exists():
            try:
                kern = json.loads(meta.read_text())
            except ValueError:
                kern = None
        pre = None
        if kern is None:
            pre = _preprocessed(code, tuple(flags))
            kern = _kernels(code, tuple(flags), pre)
        shared = _shared_names(pre, kern) if pre else []       # (no text: nothing is compiled)
        own = {k: _own_name(k) if k in shared else k for k in kern}
        if shared:
            cpp = _renamed(cpp, shared)
        if os.name == "nt":
            exports = "\n".join(f"CUDACPU_EXPORT({own[k]}, {'true' if fib else 'false'})" for k, fib in kern.items())
        elif (CACHE / f"{key}.dll").exists():
            exports = ""                     # (nothing is compiled)
        else:
            readers = _index_readers(pre or _preprocessed(code, tuple(flags)), kern)
            exports = "\n".join(f"CUDACPU_EXPORT_TIMED({own[k]}, {'true' if fib else 'false'}, {'true' if k in readers else 'false'})"
                                for k, fib in kern.items())
            cpp = _indexed(cpp)
        exports += "".join(f'\nextern "C" __declspec(dllexport) int __cc_launch_{k}(const __cc_launch_t* L) '
                           f"{{ return __cc_launch_{own[k]}(L); }}" for k in shared)
        if tables:
            exports += "".join(f'\nextern "C" __declspec(dllexport) void* __cc_table_{k}() {{ return (void*)&{k}; }}'
                               for k in dict.fromkeys(_TABLE.findall(pre or _preprocessed(code, tuple(flags)))))
        full = '#include "cuda_cpu.h"\n#line 1 "kernel.cu"\n' + cpp + "\n\n" + exports + "\n"
        path = _build_dll(full, key, what, flags)
        if not meta.exists():
            meta.write_text(json.dumps(kern))
        runtime()
        self.lib = ctypes.CDLL(str(path))
        self.kernels = kern
        self.path = path
        self._functions: dict[str, ctypes._CFuncPtr] = {}

    def table(self, name: str) -> int:
        """The address of a table the module leaves to be filled."""
        try:
            f = self.lib["__cc_table_" + name]
        except AttributeError:
            raise KeyError(f"no table {name!r} to fill in the module") from None
        f.restype = ctypes.c_void_p
        return f()

    def launcher(self, name: str):
        f = self._functions.get(name)
        if f is None:
            if name not in self.kernels:
                raise AttributeError(f"no __global__ function {name!r} in the module "
                                     f"(has {sorted(self.kernels)[:20]})")
            f = self.lib["__cc_launch_" + name]
            f.argtypes = [ctypes.c_void_p]
            f.restype = ctypes.c_int
            self._functions[name] = f
        return f


# ------------------------------------------------------------------ launching
class _Launch(ctypes.Structure):
    _fields_ = [("grid", ctypes.c_uint * 3), ("block", ctypes.c_uint * 3), ("args", ctypes.c_void_p),
                ("shmem", ctypes.c_ulonglong), ("parallel", ctypes.c_void_p), ("ftz", ctypes.c_int), ("threads", ctypes.c_int)]


def _dims(d) -> tuple[int, int, int]:
    if isinstance(d, (int, np.integer)):
        return int(d), 1, 1
    d = tuple(int(x) for x in d)
    return (d + (1, 1, 1))[:3]


def _pointer(a) -> int:
    return a.__array_interface__["data"][0]


def pack_args(args) -> tuple[ctypes.Array, list]:
    """(void* array, keep-alive list) for cuLaunchKernel-style arguments, CuPy's conversions:
    arrays pass their data pointer, NumPy scalars and 0-d host (NumPy, not stand-in) arrays their
    bytes -- a structured one (also as an array of one) is a C struct passed by value, as CuPy does (the radar's SweepArgs) --
    Python int/float/bool as int64/float64/bool."""
    n = len(args)
    slots = ctypes.create_string_buffer(16 * max(n, 1))
    ptrs = (ctypes.c_void_p * max(n, 1))()
    base = ctypes.addressof(slots)
    keep = [slots]
    for k, a in enumerate(args):
        off = 16 * k
        # (a structured host array of one item too: ArWen's rk_bookkeeping table, 64 rows of addresses in a struct)
        by_value = isinstance(a, np.generic) or (type(a) is np.ndarray and (
            a.ndim == 0 or (a.size == 1 and a.dtype.kind == "V")))
        if isinstance(a, np.ndarray) and not by_value:
            struct.pack_into("<Q", slots, off, _pointer(a))
        elif by_value:
            b = a.tobytes()
            if len(b) <= 16:
                slots[off:off + len(b)] = b
            else:
                big = ctypes.create_string_buffer(b, len(b))
                keep.append(big)
                ptrs[k] = ctypes.addressof(big)
                continue
        elif isinstance(a, bool):
            struct.pack_into("<?", slots, off, a)
        elif isinstance(a, int):
            struct.pack_into("<Q" if a >= 1 << 63 else "<q", slots, off, a)
        elif isinstance(a, float):
            struct.pack_into("<d", slots, off, a)
        elif isinstance(a, complex):
            struct.pack_into("<dd", slots, off, a.real, a.imag)
        elif a is None:
            pass
        elif hasattr(a, "ptr"):
            struct.pack_into("<Q", slots, off, int(a.ptr))
        else:
            raise TypeError(f"kernel argument {k}: unsupported type {type(a).__name__}")
        ptrs[k] = base + off
    keep.append(ptrs)
    return ptrs, keep


_FUNC_IDS: dict[int, "Function"] = {}
DEFAULT_ATTRIBUTES = {"max_threads_per_block": 1024, "shared_size_bytes": 0, "const_size_bytes": 0,
                      "local_size_bytes": 0, "num_regs": 32, "ptx_version": 86, "binary_version": 86,
                      "cache_mode_ca": 0, "max_dynamic_shared_size_bytes": 48 * 1024,
                      "preferred_shared_memory_carveout": -1}


class Function:
    """One kernel: ``f(grid, block, args, shared_mem=0, stream=None)`` like CuPy's Function."""

    def __init__(self, image: _Image, name: str, ftz: bool):
        self._image = image
        self._fn = image.launcher(name)
        self.name = self.kernel_name = name
        self.ftz = ftz
        self.fibers = image.kernels.get(name, False)
        self.attributes = dict(DEFAULT_ATTRIBUTES)
        self.ptr = id(self)
        _FUNC_IDS[self.ptr] = self

    def __call__(self, grid, block, args, shared_mem=0, stream=None, enable_cooperative_groups=False):
        g, b = _dims(grid), _dims(block)
        ptrs, keep = pack_args(tuple(args))
        L = _Launch((ctypes.c_uint * 3)(*g), (ctypes.c_uint * 3)(*b), ctypes.addressof(ptrs),
                    int(shared_mem or 0), _PARALLEL, 1 if self.ftz else 0, _THREADS)
        rc = self._fn(ctypes.byref(L))
        del keep
        if rc:
            raise RuntimeError(f"CPU kernel {self.name} waits for its block (__syncthreads or a warp "
                               "vote) but was built to run its threads one by one")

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


# ------------------------------------------------------------------ CuPy's module classes
class RawModule:
    """cupy.RawModule: compiled on first use.  CuPy appends -ftz=true to NVRTC's options; so does
    this, unless the options or ArWen's subnormal marker keep subnormals."""

    def __init__(self, code=None, *, path=None, options=(), backend="nvrtc", translate_cucomplex=False,
                 enable_cooperative_groups=False, name_expressions=None, jitify=False):
        if code is None and path is not None:
            code = Path(path).read_text(encoding="utf-8")
        self._names = {}
        if name_expressions:
            code, self._names = instantiated(code, name_expressions)
        self.code = code
        self.options = tuple(options or ())
        self.backend = backend
        self.name_expressions = name_expressions
        self.file_path = path
        _, ftz = _compile_options(self.options)
        if ftz is None:
            ftz = "GPUWM_RETAIN_SUBNORMALS" not in (code or "")
        self._ftz = ftz
        self._image = None
        self._functions: dict[str, Function] = {}

    def compile(self, log_stream=None):
        if self._image is None:
            self._image = _Image(self.code, self.options, what=_describe(self.code))
        return self

    @property
    def module(self):
        return self.compile()

    def get_function(self, name):
        name = self._names.get(name, name)
        f = self._functions.get(name)
        if f is None:
            self.compile()
            f = self._functions[name] = Function(self._image, name, self._ftz)
        return f

    def get_global(self, name):
        from .arrays import MemoryPointer
        self.compile()
        return MemoryPointer(ptr=self._image.table(name), owner=self._image)


class RawKernel:
    """cupy.RawKernel: one kernel of one source."""

    def __init__(self, code, name, options=(), backend="nvrtc", translate_cucomplex=False,
                 enable_cooperative_groups=False, jitify=False):
        self.code, self.name, self.options = code, name, tuple(options or ())
        self._module = RawModule(code=code, options=self.options)

    @property
    def kernel(self):
        return self._module.get_function(self.name)

    def compile(self, log_stream=None):
        self._module.compile()

    def __call__(self, grid, block, args, **kwargs):
        return self.kernel(grid, block, args, **kwargs)

    @property
    def attributes(self):
        return self.kernel.attributes

    def __getattr__(self, name):
        if name in DEFAULT_ATTRIBUTES:
            return self.kernel.attributes[name]
        raise AttributeError(name)


def make_image(source: str, options=()) -> bytes:
    """What ``compile_using_nvrtc`` returns on the CPU: the source and options, compiled when a
    Module loads it.  NVRTC's own default keeps subnormals (no -ftz unless asked)."""
    head = json.dumps({"options": [str(o) for o in (options or ())]})
    return IMAGE_MAGIC + head.encode() + b"\n" + source.encode("utf-8")


class Module:
    """cupy.cuda.function.Module: ``load(image)`` then ``get_function(name)``."""

    def __init__(self):
        self._image = None
        self._ftz = False
        self._functions: dict[str, Function] = {}

    def load(self, image):
        if isinstance(image, str):
            image = image.encode()
        if not bytes(image).startswith(IMAGE_MAGIC):
            raise ValueError("the CPU backend can only load images from its own compile_using_nvrtc")
        head, _, src = bytes(image)[len(IMAGE_MAGIC):].partition(b"\n")
        options = json.loads(head)["options"]
        _, ftz = _compile_options(options)
        source = src.decode("utf-8")
        self._ftz = bool(ftz)
        self._image = _Image(source, options, what=_describe(source))

    def load_file(self, path):
        self.load(Path(path).read_bytes())

    def get_function(self, name):
        f = self._functions.get(name)
        if f is None:
            f = self._functions[name] = Function(self._image, name, self._ftz)
        return f

    def get_global_var(self, name):
        return self._image.table(name)

    get_global = get_global_var


def _describe(code: str) -> str:
    names = _GLOBAL_FN.findall(code or "")
    return f"kernels {', '.join(names[:3])}{', ...' if len(names) > 3 else ''}" if names else "a kernel module"


# ------------------------------------------------------------------ ElementwiseKernel
_CTYPES = {"float32": "float", "float64": "double", "int32": "int", "int64": "long long",
           "uint32": "unsigned int", "uint64": "unsigned long long", "int16": "short", "uint16": "unsigned short",
           "int8": "signed char", "uint8": "unsigned char", "bool": "bool", "complex64": "float2",
           "complex128": "double2"}
_PARAM = re.compile(r"^\s*(raw\s+)?(const\s+)?([A-Za-z_]\w*)\s+([A-Za-z_]\w*)\s*$")
_MAXP = 32


class _RawD(ctypes.Structure):
    _fields_ = [("p", ctypes.c_void_p), ("shape", ctypes.c_longlong * 8), ("strides", ctypes.c_longlong * 8),
                ("n", ctypes.c_longlong), ("ndim", ctypes.c_int), ("contiguous", ctypes.c_int)]


class _EwCtx(ctypes.Structure):
    _fields_ = [("n", ctypes.c_longlong), ("shape", ctypes.c_longlong * 8), ("ndim", ctypes.c_int),
                ("fast", ctypes.c_int), ("ftz", ctypes.c_int), ("pad", ctypes.c_int),
                ("ptr", ctypes.c_void_p * _MAXP), ("st", (ctypes.c_longlong * 8) * _MAXP),
                ("scal", ctypes.c_void_p * _MAXP), ("raw", _RawD * _MAXP)]


_EW_PRELUDE = r"""
struct __cc_rawd { char* p; long long shape[8]; long long strides[8]; long long n; int ndim; int contiguous; };
template <class T> struct __cc_rawv {
    const __cc_rawd* d;
    __forceinline__ T& operator[](long long i) const {
        if (d->contiguous) return ((T*)d->p)[i];
        long long off = 0;
        for (int k = d->ndim - 1; k >= 0; --k) { long long q = i % d->shape[k]; i /= d->shape[k]; off += q * d->strides[k]; }
        return *(T*)(d->p + off);
    }
    __forceinline__ long long size() const { return d->n; }
    __forceinline__ T* data() const { return (T*)d->p; }
};
struct __cc_ewctx {
    long long n; long long shape[8]; int ndim; int fast; int ftz; int pad;
    char* ptr[32]; long long st[32][8]; void* scal[32]; __cc_rawd raw[32];
};
"""


def _parse_params(text: str):
    out = []
    for part in [p for p in (text or "").split(",") if p.strip()]:
        m = _PARAM.match(part)
        if not m:
            raise ValueError(f"cannot read kernel parameter {part!r}")
        raw, _const, typ, name = m.groups()
        out.append((typ, name, bool(raw)))
    return out


def _is_dtype(name: str) -> bool:
    if len(name) == 1:                       # a placeholder, as in CuPy (NumPy reads V as void, U as text, f as float32)
        return False
    if name in _CTYPES:
        return True
    try:
        np.dtype(name)
        return True
    except TypeError:
        return False


class ElementwiseKernel:
    """cupy.ElementwiseKernel: ``operation`` once per element ``i`` of the broadcast shape (or of
    ``size``), inputs by value, outputs by reference, ``raw`` arrays indexed by hand."""

    def __init__(self, in_params, out_params, operation, name="kernel", reduce_dims=True, preamble="",
                 no_return=False, return_tuple=False, loop_prep="", after_loop="", options=(), **kwargs):
        self.in_params = _parse_params(in_params)
        self.out_params = _parse_params(out_params)
        self.nin, self.nout = len(self.in_params), len(self.out_params)
        self.nargs = self.nin + self.nout
        if self.nargs > _MAXP:
            raise ValueError("too many kernel parameters for the CPU backend")
        self.operation, self.name, self.preamble = operation, name, preamble
        self.loop_prep, self.after_loop = loop_prep, after_loop
        self.no_return, self.return_tuple = no_return, return_tuple
        self.options = tuple(options or ())
        _, ftz = _compile_options(self.options)
        self.ftz = True if ftz is None else ftz
        self._dlls: dict[tuple, tuple] = {}
        self._cost: dict[tuple, float] = {}  # nanoseconds of one element

    def _resolve(self, args):
        types: dict[str, np.dtype] = {}
        params = self.in_params + self.out_params
        for (typ, _, _), a in zip(params, args):
            if not _is_dtype(typ) and isinstance(a, (np.ndarray, np.generic)) and typ not in types:
                types[typ] = np.dtype(a.dtype)
        for (typ, _, _), a in zip(params, args):
            if not _is_dtype(typ) and typ not in types and a is not None:
                types[typ] = np.result_type(a)
        return types

    def __call__(self, *args, size=None, block_size=None, stream=None):
        if len(args) not in (self.nin, self.nargs):
            raise TypeError(f"{self.name}: takes {self.nin} or {self.nargs} arguments ({len(args)} given)")
        from .arrays import placed
        args = list(args) + [None] * (self.nargs - len(args))
        params = self.in_params + self.out_params
        types = self._resolve(args)

        def dtype_of(typ):
            return np.dtype(typ) if _is_dtype(typ) else types[typ]

        shapes = [a.shape for (t, n, raw), a in zip(params, args) if not raw and isinstance(a, np.ndarray)]
        shape = tuple(np.broadcast_shapes(*shapes)) if shapes else (() if size is None else (int(size),))
        for k in range(self.nin, self.nargs):
            if args[k] is None:
                typ, name, raw = params[k]
                if raw and size is None:
                    raise ValueError(f"{self.name}: raw output {name} has to be given")
                args[k] = placed(shape, dtype_of(typ))
        n = int(size) if size is not None else int(np.prod(shape, dtype=np.int64))
        ndim = len(shape)
        if ndim > 8:
            raise ValueError("the CPU ElementwiseKernel handles up to 8 dimensions")
        ctx = _EwCtx()
        ctx.n = n
        ctx.ndim = ndim
        for d, s in enumerate(shape):
            ctx.shape[d] = s
        ctx.ftz = 1 if self.ftz else 0
        keep = []
        fast = True
        sig = []
        for k, ((typ, name, raw), a) in enumerate(zip(params, args)):
            dt = dtype_of(typ)
            if raw:
                if not isinstance(a, np.ndarray):
                    raise TypeError(f"{self.name}: raw argument {name} must be an array")
                if a.dtype != dt:
                    raise TypeError(f"{self.name}: {name} is {a.dtype}, the kernel wants {dt}")
                r = ctx.raw[k]
                r.p = _pointer(a)
                r.n = a.size
                r.ndim = a.ndim
                r.contiguous = 1 if a.flags.c_contiguous else 0
                for d in range(a.ndim):
                    r.shape[d] = a.shape[d]
                    r.strides[d] = a.strides[d]
                sig.append(("raw", dt.str))
            elif isinstance(a, np.ndarray):
                if k >= self.nin and a.shape != shape:
                    raise ValueError(f"{self.name}: output {name} has shape {a.shape}, not {shape}")
                if a.dtype != dt:
                    if k >= self.nin:
                        raise TypeError(f"{self.name}: output {name} is {a.dtype}, the kernel wants {dt}")
                    a = a.astype(dt)
                    keep.append(a)
                b = np.broadcast_to(a, shape) if a.shape != shape else a
                ctx.ptr[k] = _pointer(b)
                for d in range(ndim):
                    ctx.st[k][d] = b.strides[d]
                if not (a.shape == shape and a.flags.c_contiguous):
                    fast = False
                sig.append(("arr", dt.str))
            else:
                v = np.asarray(a, dtype=dt)
                keep.append(v)
                ctx.scal[k] = _pointer(v)
                sig.append(("val", dt.str))
        ctx.fast = 1 if fast else 0
        key = (tuple(sig), ndim)
        entry = self._dlls.get(key)
        if entry is None:
            entry = self._dlls[key] = self._build(params, sig, types)
        direct, chunk = entry
        if n > 0 and os.name != "nt":
            # by what an element cost the last time (one may be a cell, or a scan over a column), as cuda_cpu.h's launches
            cost = self._cost.get(key, 0.5)
            total = cost * n
            started = time.perf_counter_ns()
            if total >= 15000.0 and _THREADS > 1:
                grain = max(1, int(4000.0 / cost), n // (8 * _THREADS))
                _RT.cc_rt_parallel(n, chunk, ctypes.byref(ctx), grain)
                spent = (time.perf_counter_ns() - started) * min(_THREADS, (n + grain - 1) // grain)
            else:
                direct(ctypes.byref(ctx), 0, n, 0)
                spent = time.perf_counter_ns() - started
            self._cost[key] = max(0.01, 0.5 * (cost + spent / n) if key in self._cost else spent / n)
        elif n > 0:
            if n >= 32768:
                runtime().cc_rt_parallel(n, chunk, ctypes.byref(ctx), max(4096, n // (8 * threads())))
            else:
                direct(ctypes.byref(ctx), 0, n, 0)
        del keep
        outs = args[self.nin:]
        if self.no_return:
            return None
        if self.nout == 1 and not self.return_tuple:
            return outs[0]
        return tuple(outs)

    def _build(self, params, sig, types):
        lines = ['#include "cuda_cpu.h"', _EW_PRELUDE, self.preamble or ""]
        for tv, dt in types.items():
            lines.append(f"typedef {_CTYPES[np.dtype(dt).name]} {tv};")
        decl_fast, decl_slow, once = [], [], []
        for k, ((typ, name, raw), (kind, dts)) in enumerate(zip(params, sig)):
            ct = _CTYPES[np.dtype(dts).name]
            out = k >= self.nin
            if kind == "raw":
                once.append(f"const __cc_rawv<{ct}> {name}{{&__cc_c->raw[{k}]}};")
            elif kind == "val":
                once.append(f"const {ct} {name} = *({ct}*)__cc_c->scal[{k}];")
            else:
                ref = f"{ct}&" if out else f"const {ct}"
                decl_fast.append(f"{ref} {name} = (({ct}*)__cc_c->ptr[{k}])[i];")
                decl_slow.append(f"{ref} {name} = *({ct}*)(__cc_c->ptr[{k}] + __cc_off(__cc_c, {k}, i));")
        body = self.operation
        lines.append("""
static __forceinline__ long long __cc_off(const __cc_ewctx* __cc_c, int __cc_k, long long __cc_i) {
    long long __cc_o = 0;
    for (int __cc_d = __cc_c->ndim - 1; __cc_d >= 0; --__cc_d) { long long __cc_q = __cc_i % __cc_c->shape[__cc_d]; __cc_i /= __cc_c->shape[__cc_d]; __cc_o += __cc_q * __cc_c->st[__cc_k][__cc_d]; }
    return __cc_o;
}""")
        lines.append(f"""
static void __cc_ew_body(__cc_ewctx* __cc_c, long long __cc_b, long long __cc_e) {{
    const __cc_index _ind{{__cc_c->n}};
    {' '.join(once)}
    {self.loop_prep or ''}
    if (__cc_c->fast) {{
        for (long long i = __cc_b; i < __cc_e; ++i) {{ {' '.join(decl_fast)} {{ {body}; }} }}
    }} else {{
        for (long long i = __cc_b; i < __cc_e; ++i) {{ {' '.join(decl_slow)} {{ {body}; }} }}
    }}
    {self.after_loop or ''}
}}
extern "C" __declspec(dllexport) void __cc_ew_chunk(void* vc, long long b, long long e, int) {{
    __cc_ewctx* __cc_c = (__cc_ewctx*)vc;
    const __cc_fpstate fp = __cc_ftz(__cc_c->ftz);
    __cc_ew_body(__cc_c, b, e);
    __cc_ftz_restore(fp);
}}
extern "C" __declspec(dllexport) void __cc_ew_chunk_direct(void* vc, long long b, long long e, int w) {{
    __cc_ew_chunk(vc, b, e, w);
}}
""")
        src = "\n".join(lines)
        flags, _ = _compile_options(self.options)
        key = "ew-" + hashlib.sha256(("\n".join([_compiler_id(), " ".join(flags), src])).encode()).hexdigest()[:28]
        path = _build_dll(src, key, f"elementwise kernel {self.name}", flags)
        runtime()
        lib = ctypes.CDLL(str(path))
        direct = lib["__cc_ew_chunk_direct"]
        direct.argtypes = [ctypes.c_void_p, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_int]
        direct.restype = None
        chunk = ctypes.cast(lib["__cc_ew_chunk"], ctypes.c_void_p).value
        self._libs = getattr(self, "_libs", []) + [lib]
        return direct, chunk


class ReductionKernel:
    """cupy.ReductionKernel for the reductions of whole numbers that have NumPy's own function: the map as an ElementwiseKernel, NumPy the rest."""
    _MAP = ElementwiseKernel
    _BY = {"a|b": np.bitwise_or, "a||b": np.logical_or, "a+b": np.add}

    def __init__(self, in_params, out_params, map_expr, reduce_expr, post_map_expr, identity, name="reduce_kernel",
                 reduce_type=None, reduce_dims=True, preamble="", options=()):
        out = _parse_params(out_params)
        by = self._BY.get(re.sub(r"\s", "", reduce_expr))
        if by is None or len(out) != 1 or not _is_dtype(out[0][0]) or np.dtype(out[0][0]).kind not in "iub" or reduce_type is not None \
                or re.sub(r"\s", "", post_map_expr) != f"{out[0][1]}=a" or str(identity) not in ("0", "false"):
            raise NotImplementedError(f"ReductionKernel {name}: not available on the CPU backend yet")
        self.name, self._by, self._type = name, by, np.dtype(out[0][0])
        self._map = self._MAP(in_params, out_params, f"{out[0][1]} = ({map_expr})", name + "_map", preamble=preamble, options=options)

    def __call__(self, *args, axis=None, keepdims=False, out=None, stream=None):
        import cupy as cp
        found = self._by.reduce(cp.asnumpy(self._map(*args)), axis=axis, keepdims=keepdims)
        found = cp.asarray(np.asarray(found, dtype=self._type))
        if out is None:
            return found
        out[...] = found
        return out
