"""The CPU backend: ArWen (gpuwm) and the viewer run on the processor instead of an NVIDIA GPU.

Nothing in ArWen changes.  ``shim/`` holds a stand-in for the parts of CuPy that ArWen and the
viewer use (``cupy``, ``cupyx``, ``cupy_backends``): arrays are NumPy arrays with CuPy's few
extra attributes (:mod:`.arrays`), and CUDA source handed to ``cp.RawModule`` & co. -- ArWen's
own kernels, unchanged -- is compiled as C++ for the CPU by clang (the ``ziglang`` wheel, or Apple's on a Mac) and run
on a thread pool (:mod:`.kernels`, ``runtime/``).  :func:`arhtmodelviewer.backend.activate` puts
``shim/`` in front of the import path, so ``import cupy`` finds it; with the CUDA backend it is
never loaded.
"""
from __future__ import annotations

import ctypes
import functools
import os
import platform
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHIM = HERE / "shim"
RUNTIME = HERE / "runtime"
PROJECT = HERE.parents[1]
CACHE = Path(os.environ.get("ARHTMODELVIEWER_CPU_KERNEL_CACHE") or PROJECT / "runtime" / "cache" / "cpu-kernels")


def threads() -> int:
    """Worker threads for kernels: every logical CPU unless ARHTMODELVIEWER_CPU_THREADS says otherwise."""
    env = os.environ.get("ARHTMODELVIEWER_CPU_THREADS", "").strip()
    if env.isdigit() and int(env) > 0:
        return int(env)
    return max(1, os.cpu_count() or 1)


def no_gpu_images() -> None:
    """ArWen 3.1 puts its ready-made NVIDIA kernel images in front of CuPy's compiler at the first kernel it asks for.
    The processor has no use for them (and must never be handed one): that step does nothing here."""
    try:
        from gpuwm.core import device_cache
    except ImportError:                      # ArWen not installed (yet), or one without that step
        return
    if hasattr(device_cache, "_install_prebuilt_images"):
        device_cache._install_prebuilt_images = lambda: None
    from . import hostlib
    hostlib.install()                        # (a Mac: the one native library ArWen has no build of)


def compiler_available() -> bool:
    import importlib.util
    return importlib.util.find_spec("ziglang") is not None or apple_clang()


@functools.lru_cache(maxsize=1)
def apple_clang() -> bool:
    """A Mac with Apple's command line tools (without them /usr/bin/clang++ only asks to install them)."""
    if sys.platform != "darwin":
        return False
    try:
        return subprocess.run(["/usr/bin/xcode-select", "-p"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _sysctl(name: str, size: int = 256) -> bytes:
    buf, n = ctypes.create_string_buffer(size), ctypes.c_size_t(size)
    if ctypes.CDLL(None).sysctlbyname(name.encode(), buf, ctypes.byref(n), None, ctypes.c_size_t(0)):
        return b""
    return buf.raw[:n.value]


def _mac_ram() -> tuple[int, int]:
    """(available, total): free, inactive and purgeable pages count as available, as Activity Monitor has it."""
    total = int.from_bytes(_sysctl("hw.memsize"), "little")
    lib = ctypes.CDLL(None)
    lib.mach_host_self.restype = ctypes.c_uint
    lib.host_statistics64.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    vm, count = (ctypes.c_uint32 * 64)(), ctypes.c_uint(38)          # vm_statistics64, HOST_VM_INFO64 = 4
    if not total or lib.host_statistics64(lib.mach_host_self(), 4, vm, ctypes.byref(count)):
        return total // 2, total
    page = os.sysconf("SC_PAGE_SIZE")
    return min(total, (vm[0] + vm[2] + vm[22]) * page), total        # free, inactive, purgeable


def ram() -> tuple[int, int]:
    """(available, total) bytes of RAM."""
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return int(st.ullAvailPhys), int(st.ullTotalPhys)
    if sys.platform == "darwin":
        return _mac_ram()
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                info[k] = int(v.split()[0]) * 1024
        return info.get("MemAvailable", info.get("MemFree", 0)), info.get("MemTotal", 0)
    except OSError:
        return 4 << 30, 8 << 30


def cpu_name() -> str:
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    if sys.platform == "darwin":
        name = _sysctl("machdep.cpu.brand_string").rstrip(b"\0").decode(errors="replace").strip()
        if name:
            return name
    return platform.processor() or "CPU"
