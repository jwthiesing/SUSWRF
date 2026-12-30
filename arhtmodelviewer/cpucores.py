"""The model's thread kept on the CPU's fast cores.

On a CPU with fast (P) and slow (E) cores Windows may put the run's thread on a slow one.  That thread queues every
GPU launch: on a 13700K a 1 km storm ran at 45x real time on the E-cores and 90x on the P-cores (2026-12-23).
``prefer_fast`` gives the calling thread the cores of the highest efficiency class (Windows CPU sets: a preference of
this thread alone, the page's and the Level II writers' threads still go anywhere) and turns its power throttling off.
CPUs with one kind of core, and other systems, are left alone.  ARHT_ANY_CORES=1 turns it off."""
from __future__ import annotations

import logging
import os
import struct
import sys

log = logging.getLogger(__name__)


def parse(raw: bytes) -> list[tuple[int, int]]:
    """(CPU set id, efficiency class) of each logical CPU, from SYSTEM_CPU_SET_INFORMATION records."""
    out, at = [], 0
    while at + 20 <= len(raw):
        size, kind, cid = struct.unpack_from("<III", raw, at)
        if size < 20:
            break
        if kind == 0:
            out.append((cid, raw[at + 18]))
        at += size
    return out


def fast_ids(cpus: list[tuple[int, int]]) -> list[int]:
    """The ids of the fastest class of cores; empty when all are alike."""
    classes = {c for _, c in cpus}
    return [i for i, c in cpus if c == max(classes)] if len(classes) > 1 else []


def _mac_fast() -> int:
    """macOS picks cores by a thread's quality of service: this one's at the top (the slow cores are for the rest)."""
    try:
        import ctypes as C
        return 0 if C.CDLL(None).pthread_set_qos_class_self_np(C.c_uint(0x21), C.c_int(0)) else (os.cpu_count() or 1)
    except Exception as exc:                 # noqa: BLE001 - never worth the run
        log.warning("fast CPU cores not selected: %s", exc)
        return 0


def prefer_fast() -> int:
    """The calling thread on the fast cores: how many logical CPUs that is, 0 when nothing was changed."""
    if os.environ.get("ARHT_ANY_CORES") == "1":
        return 0
    if sys.platform == "darwin":
        return _mac_fast()
    if os.name != "nt":
        return 0
    try:
        import ctypes as C
        k = C.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = k.GetCurrentThread.restype = C.c_void_p
        info = k.GetSystemCpuSetInformation
        info.argtypes = [C.c_void_p, C.c_ulong, C.POINTER(C.c_ulong), C.c_void_p, C.c_ulong]
        need = C.c_ulong(0)
        info(None, 0, C.byref(need), k.GetCurrentProcess(), 0)
        buf = C.create_string_buffer(max(1, need.value))
        if not info(buf, need.value, C.byref(need), k.GetCurrentProcess(), 0):
            return 0
        ids = fast_ids(parse(buf.raw[:need.value]))
        if not ids:
            return 0
        k.SetThreadSelectedCpuSets.argtypes = [C.c_void_p, C.POINTER(C.c_ulong), C.c_ulong]
        if not k.SetThreadSelectedCpuSets(k.GetCurrentThread(), (C.c_ulong * len(ids))(*ids), len(ids)):
            log.warning("fast CPU cores not selected: error %d", C.get_last_error())
            return 0
        # THREAD_POWER_THROTTLING_STATE: version 1, execution speed controlled, throttling off
        state = (C.c_ulong * 3)(1, 1, 0)
        k.SetThreadInformation.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_ulong]
        k.SetThreadInformation(k.GetCurrentThread(), 3, state, C.sizeof(state))
        return len(ids)
    except Exception as exc:                 # noqa: BLE001 - never worth the run
        log.warning("fast CPU cores not selected: %s", exc)
        return 0
