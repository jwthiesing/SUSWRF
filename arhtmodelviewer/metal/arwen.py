"""Places where ArWen asks "is this a NumPy array?" and means "is this in host memory?".  Ours are both; these keep to its GPU route."""
from __future__ import annotations

import numpy as np


def install() -> None:
    try:
        from gpuwm.core import diagnostics as D
    except ImportError:                                  # ArWen not installed (yet)
        return
    host = D._update_host_diagnostics
    if hasattr(host, "__metal_host__"):
        return

    def eos(state, opt, window=None):
        """The forecast's own calc_p_alpha kernel for a state in the pool, as CUDA runs it: the host library's would make the CPU wait twice a step.
        (ArWen's kernels agree with the host library to rounding, not bit for bit.)"""
        from .arrays import ndarray
        if type(state.p) is not ndarray or D.DIAGNOSTICS_ENABLED:
            return host(state, opt, window)
        nz, ny, nx = state.p.shape
        j0, i0, nyw, nxw = D._validated_window(window, ny, nx)
        moist = state.qv is not None and not getattr(state, "use_theta_m", 0)
        i4 = np.int32
        D.get_kernel("diagnostics", "calc_p_alpha", (nz, ny, nx))(((nxw * nyw + D._THREADS - 1) // D._THREADS,), (D._THREADS,), (
            state.thp, state.php, state.mup, state.thb, state.phb, state.dphb_resid, state.alb, state.rdnw, state.c1h, state.c2h, state.c3h, state.c4h,
            state.c3f, state.c4f, state.dc3f, state.dc4f, state.mub2d, state.qv if moist else state.thp, np.float32(0.0 if state.p_top is None else state.p_top),
            i4(opt), i4(moist), i4(state.thb.ndim == 3), i4(nz), i4(ny), i4(nx), i4(j0), i4(i0), i4(nyw), i4(nxw), state.p, state.al, state.alt))
    eos.__metal_host__ = host
    D._update_host_diagnostics = eos

    from gpuwm.core.state import DomainState
    total_mu = DomainState.total_mu

    def on_gpu(self):
        from .arrays import ndarray
        return self.mub2d + self.mup if type(self.mup) is ndarray and type(self.mub2d) is ndarray else total_mu(self)
    DomainState.total_mu = on_gpu

    try:
        from gpuwm.core import settled
    except ImportError:                                  # (before ArWen 3.1.4)
        return
    # Its written-down launches hold bare addresses; a table of addresses has to be known for one here (kernels._table).  A kernel
    # that is not CuPy's own is launched from its arguments every time, which gives the same numbers.
    settled._cupys = lambda kernel: False
