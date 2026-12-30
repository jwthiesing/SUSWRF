"""A nest's boundary tables, made on the GPU.

gpuwm builds a nest's tables from host arrays: each model step the strips of the parent's air came off the GPU, were
differenced on the CPU and went back up in ~48 pieces a field set.  Here they never leave it.  The numbers are the
same bit for bit: the strips are float32, and gpuwm's double-precision (after - before) / seconds, rounded to float32
as its upload rounds it, is done in one kernel (but for values under 1.2e-38, which one route or the other rounds
to 0).  Whatever this does not cover goes gpuwm's way (``Strips.to_host``).
"""
from __future__ import annotations

import dataclasses
import logging
import math

import numpy as np

from .backend import on_metal, on_nvidia

log = logging.getLogger(__name__)

SIDES = ("west", "east", "south", "north")
ON_DEVICE = True            # (False: gpuwm's host route; set so when gpuwm is not laid out as this expects)
_FILL = None
# what gpuwm's host-side copy of the tables holds: only its shapes are read once they are on the GPU, and a NaN shows
# at once if that ever changes
_UNREAD = np.frombuffer(np.float64(math.nan).tobytes(), dtype=np.float64).reshape(())


@dataclasses.dataclass(frozen=True)
class Strips:
    """The four edge strips of every boundary field at one time: ``flat`` (float32, on the GPU) holds them one after
    another as ``layout`` ((side, field, shape), ...) lists them, fields sorted, SIDES in order."""

    flat: object
    layout: tuple

    def to_host(self) -> dict:
        """{side: {field: float64 host array}}, as gpuwm's extract_lateral_side gives them."""
        return split(self.flat.astype(np.float64).get(), self.layout)


def split(flat, layout) -> dict:
    out = {side: {} for side in SIDES}
    off = 0
    for side, name, shape in layout:
        size = math.prod(shape)
        out[side][name] = flat[off:off + size].reshape(shape)
        off += size
    return out


def attach(st, before, after, start: float, end: float, width: int) -> None:
    """gpuwm's boundary tables of state ``st``: linear from ``before`` at ``start`` to ``after`` at ``end``."""
    global ON_DEVICE
    try:
        if _covers(st, before, after):
            _attach_device(st, before, after, start, end, width)
            return
    except (AttributeError, ImportError, KeyError, TypeError) as exc:
        ON_DEVICE = False
        log.warning("nest edge tables go through the CPU again, slower: gpuwm is not as expected (%s)", exc)
    _attach_host(st, before, after, start, end, width)


def usable(dtypes) -> bool:
    """Whether strips of these dtypes may stay on the GPU (tried on NVIDIA cards and Apple's GPUs only)."""
    return ON_DEVICE and dtypes == {np.dtype(np.float32)} and (on_nvidia() or on_metal())


def _attach_device(st, before, after, start, end, width) -> None:
    from gpuwm.ingest import lateral_bc as bc
    kept = getattr(st, "_edge_tables", None)
    if kept is None or kept[0] is not st._lateral_boundary_device or kept[1] != after.layout:
        interval = bc.BoundaryInterval(start, end, _shapes_only(after.layout))
        bc.attach_lateral_boundaries(st, bc.LateralBoundaries((interval,), width, 1, 4))
        _check_places(st, after.layout)
        places = _places(after.layout)          # (kept on the state, so it goes with the nest)
    else:
        places = kept[2]
        interval = dataclasses.replace(st.lateral_boundaries.intervals[0], start_seconds=start, end_seconds=end)
        old = st._lateral_boundary_device
        # a new record over the same arrays: nothing gpuwm worked out from the last tables can be taken for these
        st._lateral_boundary_device = bc._DeviceLateralBoundaries(
            old.intervals, {id(interval): 0}, old.weights, old.scratch_slots, old.device_nbytes,
            next_weight_slot=old.next_weight_slot, clock=old.clock)
        st.lateral_boundaries = dataclasses.replace(st.lateral_boundaries, intervals=(interval,))
    _fill(st._scratch["lbc_forcing_tables"], before.flat, after.flat, places, end - start)
    st._edge_tables = (st._lateral_boundary_device, after.layout, places)


def _covers(st, before, after) -> bool:
    from gpuwm.ingest import lateral_bc as bc
    return (isinstance(before, Strips) and isinstance(after, Strips) and before.layout == after.layout
            and not getattr(st, "_moving_frame_velocity", None)
            and bc._HYDROMETEOR_RING_FIELDS.isdisjoint(name for _, name, _ in after.layout))


def _attach_host(st, before, after, start, end, width) -> None:
    from gpuwm.ingest import lateral_bc as bc
    before, after = (s.to_host() if isinstance(s, Strips) else s for s in (before, after))
    interval = bc.build_lateral_interval_from_sides(before, after, start_seconds=start, end_seconds=end)
    bc.attach_lateral_boundaries(st, bc.LateralBoundaries((interval,), width, 1, 4))


def _shapes_only(layout) -> dict:
    from gpuwm.ingest.lateral_bc import FieldBoundary, SideBoundary
    fields: dict = {}
    for side, name, shape in layout:
        a = np.broadcast_to(_UNREAD, shape)
        fields.setdefault(name, {})[side] = SideBoundary(a, a)
    return {name: FieldBoundary(**sides) for name, sides in fields.items()}


def _fill(packed, before, after, places, seconds: float) -> None:
    global _FILL
    import cupy as cp
    if _FILL is None:
        _FILL = cp.ElementwiseKernel(
            "float32 b, float32 a, int32 at, int32 size, float64 seconds", "raw float32 out",
            "out[at] = b; out[at + size] = (float)(((double)a - (double)b) / seconds);", "atmos_nest_edge_tables"
        ) if not on_metal() else cp.ElementwiseKernel(      # (no binary64 there: the last digit can differ)
            "float32 b, float32 a, int32 at, int32 size, float32 seconds", "raw float32 out",
            "out[at] = b; out[at + size] = (a - b) / seconds;", "atmos_nest_edge_tables")
    _FILL(before, after, *places, seconds, packed)


def _check_places(st, layout) -> None:
    """gpuwm's views of its packed tables are where ``_fill`` writes them."""
    packed, fields = st._scratch["lbc_forcing_tables"], st._lateral_boundary_device.intervals[0].fields
    at = packed.data.ptr
    for side, name, shape in layout:
        strip = getattr(fields[name], side)
        for table in (strip.value, strip.tendency):
            if table.data.ptr != at or table.shape != shape or table.dtype != np.float32:
                raise TypeError(f"the {side} {name} table is not where it should be")
            at += table.nbytes
    if at != packed.data.ptr + packed.nbytes:
        raise TypeError("the packed tables hold more than the strips")


def _places(layout):
    """Each strip value's place in gpuwm's packed tables, and its strip's size: gpuwm packs each strip's values, then
    its tendencies, strip after strip."""
    import cupy as cp
    at, sizes, off = [], [], 0
    for _, _, shape in layout:
        n = math.prod(shape)
        at.append(np.arange(2 * off, 2 * off + n, dtype=np.int32))
        sizes.append(np.full(n, n, dtype=np.int32))
        off += n
    return cp.asarray(np.concatenate(at)), cp.asarray(np.concatenate(sizes))
