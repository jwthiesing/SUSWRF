"""ArWen (gpuwm) and the viewer on an Apple GPU: the Metal counterpart of arhtmodelviewer/cpu.

``shim/`` is the ``cupy`` stand-in: arrays are NumPy arrays whose memory is in shared Metal buffers (:mod:`.arrays`), and a
CUDA kernel is translated to Metal and launched on the GPU (:mod:`.kernels`), or, where it cannot be, run by the CPU backend's
build of the same source over the same memory.  :mod:`.rt` is the C side: the memory pool, batches of launches and the syncs.
:func:`activate` puts ``shim/`` in front of the import path.  docs/METAL.md has the rules.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHIM = HERE / "shim"
CACHE = Path(os.environ.get("ARHTMODELVIEWER_METAL_CACHE") or HERE.parents[1] / "runtime" / "cache" / "metal")


WHY = ""                           # what stood in the way, after available() said no


def available() -> bool:
    """An Apple GPU this runtime can use, and the compiler its C side is built with."""
    global WHY
    if sys.platform != "darwin":
        return False
    try:
        from . import rt
        rt.lib()
        return True
    except (OSError, RuntimeError) as e:
        WHY = str(e)
        return False


def activate() -> None:
    """``import cupy`` finds the Metal stand-in from here on (before anything imported CuPy).  ``arhtmodelviewer`` has to be
    imported first: it is where the CPU half of the kernels comes from, and its own activate() must not run after this one."""
    if "cupy" in sys.modules and not getattr(sys.modules["cupy"], "__metal_backend__", False):
        raise RuntimeError("the Metal backend has to be chosen before CuPy is imported")
    from . import rt
    rt.lib()
    from . import arrays, translate
    translate.set_numerics()
    arrays.patch_numpy()
    sys.path[:] = [str(SHIM)] + [p for p in sys.path if p != str(SHIM)]
    from . import arwen
    arwen.install()
