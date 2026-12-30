"""A nest's boundary tables made on the GPU (nestedges.py) hold what gpuwm's own host route puts there, bit for bit
(an Apple GPU divides the tendency in binary32: to its last digits)."""
import hashlib
import unittest

import numpy as np

try:
    import arhtmodelviewer                       # noqa: F401 - first: it chooses the backend cupy is
    import cupy as cp
    from arhtmodelviewer.backend import on_metal, on_nvidia
    GPU = on_nvidia() and cp.cuda.runtime.getDeviceCount() > 0
    METAL = on_metal()
except Exception:                                # noqa: BLE001 - no CuPy, no card
    GPU = METAL = False

WIDTH, NZ, NY, NX = 5, 7, 23, 31


class State:
    """As much of a gpuwm state as its boundary tables touch."""

    def __init__(self):
        self._scratch, self.elapsed_seconds = {}, 0.0

    def scratch(self, shape, slot):
        a = self._scratch.get(slot)
        if a is None or a.shape != tuple(shape):
            a = self._scratch[slot] = cp.empty(shape, cp.float32)
        return a


def air(seed):
    rng = np.random.default_rng(seed)
    shapes = {"u": (NZ, NY, NX + 1), "v": (NZ, NY + 1, NX), "phi": (NZ + 1, NY, NX), "theta": (NZ, NY, NX),
              "qv": (NZ, NY, NX), "mu": (1, NY, NX)}
    return {n: cp.asarray(rng.normal(0.0, 10.0 ** rng.integers(-6, 6), s), dtype=cp.float32)
            for n, s in shapes.items()}


@unittest.skipUnless(GPU or METAL, "needs an NVIDIA or an Apple GPU")
class NestEdges(unittest.TestCase):
    def tables(self, st):
        from gpuwm.ingest.lateral_bc import _resident_interval
        served = _resident_interval(st, st.lateral_boundaries.interval_at(self.now))
        return {(name, side, what): getattr(getattr(field, side), what).get()
                for name, field in served.fields.items() for side in ("west", "east", "south", "north")
                for what in ("value", "tendency")}

    def assertSame(self, here, there, msg=None):
        here, there = self.tables(here), self.tables(there)
        self.assertEqual(here.keys(), there.keys(), msg)
        for k, a in here.items():
            if METAL and k[2] == "tendency":
                np.testing.assert_allclose(a, there[k], rtol=3e-7, err_msg=f"{k} {msg}")
            else:
                self.assertEqual(hashlib.sha256(a.tobytes()).digest(), hashlib.sha256(there[k].tobytes()).digest(), (k, msg))

    def test_same_tables_as_gpuwms_host_route_step_after_step(self):
        from arhtmodelviewer import nestedges
        from arhtmodelviewer.nest import _extract_sides
        here, there = State(), State()
        strips = [_extract_sides(air(k), WIDTH) for k in range(4)]
        self.assertIsInstance(strips[0], nestedges.Strips)
        for k, (before, after) in enumerate(zip(strips, strips[1:])):
            start, end = 6.0 * k, 6.0 * (k + 1) + 1.0e-3
            self.now = start + 2.0
            nestedges.attach(here, before, after, start, end, WIDTH)
            nestedges.attach(there, before.to_host(), after.to_host(), start, end, WIDTH)
            self.assertSame(here, there, f"step {k}")

    def test_an_expired_table_is_refused(self):
        from arhtmodelviewer import nestedges
        from arhtmodelviewer.nest import _extract_sides
        st = State()
        a, b = (_extract_sides(air(k), WIDTH) for k in (1, 2))
        nestedges.attach(st, a, b, 0.0, 6.0, WIDTH)
        nestedges.attach(st, b, a, 6.0, 12.0, WIDTH)
        with self.assertRaises(ValueError):
            st.lateral_boundaries.interval_at(3.0)


    def one_step(self):
        """The tables and the route after one attach, against gpuwm's own."""
        from arhtmodelviewer import nestedges
        from arhtmodelviewer.nest import _extract_sides
        a, b = (_extract_sides(air(k), WIDTH) for k in (1, 2))
        here, there = State(), State()
        self.now = 1.0
        nestedges.attach(here, a, b, 0.0, 6.0, WIDTH)
        host = [s.to_host() if isinstance(s, nestedges.Strips) else s for s in (a, b)]
        nestedges._attach_host(there, *host, 0.0, 6.0, WIDTH)
        self.assertSame(here, there)
        return a

    def test_another_gpuwm_gets_its_own_route(self):
        from unittest import mock
        from arhtmodelviewer import nestedges
        from gpuwm.ingest import lateral_bc
        for broken in (mock.patch.object(lateral_bc, "_HYDROMETEOR_RING_FIELDS", None),
                       mock.patch.object(nestedges, "_check_places", side_effect=TypeError("moved"))):
            with mock.patch.object(nestedges, "ON_DEVICE", True), broken, self.assertLogs(nestedges.log, "WARNING"):
                self.one_step()
                self.assertFalse(nestedges.ON_DEVICE)

    def test_off_on_amd(self):
        from unittest import mock
        from arhtmodelviewer import nestedges
        with mock.patch.object(nestedges, "on_nvidia", return_value=False), mock.patch.object(nestedges, "on_metal", return_value=False):
            self.assertIsInstance(self.one_step(), dict)


@unittest.skipUnless(GPU, "needs gpuwm and its GPU")
class SwitchAnswers(unittest.TestCase):
    def test_arwen_is_left_alone_on_amd(self):
        from unittest import mock
        from arhtmodelviewer import arwencache
        with (mock.patch.object(arwencache, "on_nvidia", return_value=False),
              mock.patch.object(arwencache, "_installed", False), mock.patch.object(arwencache, "_install") as put):
            arwencache.fresh()
        put.assert_not_called()

    def test_arwens_answers_are_kept(self):
        from arhtmodelviewer import arwencache
        from gpuwm import physics_registry
        from gpuwm.core import kernels, regional_speed, thompson_runtime
        arwencache.fresh()
        for fn in (regional_speed.requested_by, regional_speed._switch_enabled,
                   physics_registry.consumer_row_for_selector):
            self.assertTrue(hasattr(fn, "__wrapped__"), fn)
        self.assertEqual(kernels._resolve_fast_libm.__module__, arwencache.__name__)
        self.assertIs(thompson_runtime.Path, arwencache._Located)

    def test_a_changed_switch_is_seen_at_the_next_step(self):
        import os
        from arhtmodelviewer import arwencache
        from gpuwm.core import regional_speed
        name = "GPUWM_REGIONAL_YSU_REUSE"
        was = os.environ.pop(name, None)
        try:
            for value, on in ((None, False), ("1", True), ("0", False)):
                if value is not None:
                    os.environ[name] = value
                arwencache.fresh()
                self.assertEqual(bool(regional_speed._switch_enabled(name)), on)
        finally:
            os.environ.pop(name, None)
            if was is not None:
                os.environ[name] = was
            arwencache.fresh()


if __name__ == "__main__":
    unittest.main()
