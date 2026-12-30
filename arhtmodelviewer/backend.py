"""Which processor runs the model: a GPU through CuPy (NVIDIA's CUDA, or AMD's ROCm on Linux / WSL2),
an Apple GPU through Metal, or the CPU.

Chosen once per process, before ArWen or CuPy is imported, from ``ARHTMODELVIEWER_BACKEND``
(``python -m arhtmodelviewer serve --backend ...`` sets it):

- ``cuda``: CuPy and NVIDIA's CUDA, exactly as before the CPU backend existed;
- ``cpu``: the processor (:mod:`arhtmodelviewer.cpu`): ``import cupy`` finds the viewer's CPU
  stand-in, which runs ArWen's own CUDA kernels compiled for the CPU;
- ``metal``: the GPU of a Mac with Apple silicon (:mod:`arhtmodelviewer.metal`): a CuPy stand-in too, which translates
  the CUDA kernels to Metal.  Only when asked for: it is new (docs/METAL.md);
- ``auto`` (default): ``cuda`` when CuPy is installed and Windows has an NVIDIA driver, ``cpu``
  otherwise.

AMD GPUs: CuPy's ROCm build (Linux, or WSL2 on a Radeon that AMD's WSL driver supports) runs the same raw CUDA
kernels through HIP; ``cuda`` is then that build (``cp.cuda.runtime.is_hip``), and hip_compat() selects ArWen's own
AMD backend, which translates the kernels.  There is no ROCm build of CuPy for Windows: an AMD card there runs the
model on the CPU (docs/AMD.md).
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

ENV = "ARHTMODELVIEWER_BACKEND"
CHOICES = ("auto", "cuda", "metal", "cpu")
NAME: str | None = None          # the active backend once activate() ran


def _nvidia_driver() -> bool:
    if os.name == "nt":
        root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        return (root / "System32" / "nvcuda.dll").exists()
    return Path("/proc/driver/nvidia/version").exists() or Path("/dev/nvidiactl").exists()


def _rocm() -> bool:
    """A ROCm GPU (Linux / WSL2): AMD's kernel driver, or the WSL2 GPU bridge with ROCm installed."""
    if os.name == "nt":
        return False
    return Path("/dev/kfd").exists() or (Path("/dev/dxg").exists() and Path("/opt/rocm").exists())


def amd_on_windows() -> bool:
    """Windows with an AMD GPU (its HIP runtime ships with the driver) and no NVIDIA one."""
    if os.name != "nt" or _nvidia_driver():
        return False
    root = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    try:
        return any(root.glob("amdhip64*.dll"))
    except OSError:
        return False


def resolve(requested: str | None = None) -> str:
    want = (requested or os.environ.get(ENV) or "auto").strip().lower()
    if want not in CHOICES:
        raise ValueError(f"{ENV} must be one of {', '.join(CHOICES)} (not {want!r})")
    if want != "auto":
        return want
    if importlib.util.find_spec("cupy") is not None and (_nvidia_driver() or _rocm()):
        return "cuda"
    return "cpu"


def activate(requested: str | None = None) -> str:
    """Pick the backend for this process (idempotent; the first call decides)."""
    global NAME
    if NAME is not None:
        return NAME
    name = resolve(requested)
    if name == "cpu":
        if "cupy" in sys.modules and not getattr(sys.modules["cupy"], "__cpu_backend__", False):
            raise RuntimeError("the CPU backend has to be chosen before CuPy is imported")
        from . import cpu
        shim = str(cpu.SHIM)
        if shim not in sys.path:
            sys.path.insert(0, shim)
        cpu.no_gpu_images()
    elif name == "metal":
        from . import cpu, metal
        if not metal.available():
            raise RuntimeError("the Metal backend needs a Mac with Apple silicon and Apple's Command Line Tools"
                               + (f" ({metal.WHY})" if metal.WHY else ""))
        cpu.no_gpu_images()                # ArWen's host library, as on the CPU
        metal.activate()
    if sys.platform == "darwin" and name in ("cpu", "metal"):
        from . import cam3_mac, netcdf_mac, p3_mac, wrf_tables_mac
        p3_mac.install()                   # P3's lookup tables, which ArWen reads with a library it has no Mac build of
        wrf_tables_mac.install()           # and Jensen-ISHMAEL's
        cam3_mac.install()                 # and CAM3 radiation's
        netcdf_mac.install()               # and RTE-RRTMGP's
    NAME = name
    os.environ[ENV] = name                 # child processes (the server's engine) follow
    if name == "cuda" and _rocm():
        hip_compat()
    return name


# NVRTC's fast-math flag, which ArWen's AMD backend passes on as it is; it translates the other options itself
_HIP_OPTIONS = {"-use_fast_math": "-ffast-math", "--use_fast_math": "-ffast-math"}
_HIP_PATCHED = False


def hip_options(options) -> tuple:
    return tuple(_HIP_OPTIONS.get(o, o) for o in options or ())


def hip_compat() -> bool:
    """With CuPy's ROCm build: select ArWen's AMD backend, which translates every kernel compiled through CuPy (the
    viewer's own too), 32-lane warp votes on 64-lane cards included, so kernel source must reach it unchanged.
    Nothing on CUDA.  True when installed."""
    global _HIP_PATCHED
    if _HIP_PATCHED:
        return True
    try:
        import cupy as cp
    except Exception:                       # noqa: BLE001 - no CuPy, no GPU: nothing to patch
        return False
    if not getattr(cp.cuda.runtime, "is_hip", False):
        return False
    os.environ["GPUWM_BACKEND"] = "amd"     # the only one a ROCm CuPy can run; child processes follow
    from gpuwm.backend import get_backend
    get_backend()                           # hooks CuPy's compiler now, before the viewer's first kernel

    base_module, base_kernel = cp.RawModule, cp.RawKernel

    class RawModule(base_module):           # (CuPy's are extension types: subclassed, not patched)
        def __init__(self, *args, **kw):
            if "options" in kw:
                kw["options"] = hip_options(kw["options"])
            super().__init__(*args, **kw)

    class RawKernel(base_kernel):
        def __init__(self, code, name, options=(), **kw):
            super().__init__(code, name, hip_options(options), **kw)

    cp.RawModule, cp.RawKernel = RawModule, RawKernel
    _HIP_PATCHED = True
    return True


def is_cpu() -> bool:
    return (NAME or activate()) == "cpu"


def on_metal() -> bool:
    return (NAME or activate()) == "metal"


def plain_paths() -> bool:
    """Whether to take the plain route where a faster one was written for CUDA: on the CPU, and on Metal until each
    has been checked there."""
    return is_cpu() or on_metal()


def describe() -> str:
    """What runs the model, for the page and the logs."""
    if is_cpu():
        from .cpu import cpu_name, threads
        return f"CPU ({cpu_name()}, {threads()} threads)"
    if on_metal():
        from .metal import rt
        return f"{rt.device()[0]} GPU (Metal)"
    try:
        import cupy as cp
        name = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
        api = "ROCm" if getattr(cp.cuda.runtime, "is_hip", False) else "CUDA"
        return (name.decode() if isinstance(name, bytes) else str(name)) + f" ({api})"
    except Exception:                       # noqa: BLE001 - no card to ask
        return "NVIDIA GPU (CUDA)"


def note() -> str | None:
    """Why the model runs where it does, when that is not what the user may expect (shown in the Log)."""
    if is_cpu() and amd_on_windows():
        return ("an AMD GPU is installed, but CuPy has no ROCm build for Windows, so the model runs on the CPU; "
                "for the GPU, run it under WSL2 or Linux with ROCm and CuPy for ROCm (docs/AMD.md)")
    return None


def on_nvidia() -> bool:
    """Whether CuPy is the CUDA build on an NVIDIA card: not the CPU stand-in, not ROCm."""
    import cupy as cp
    return not getattr(cp, "__cpu_backend__", False) and not getattr(cp.cuda.runtime, "is_hip", False)
