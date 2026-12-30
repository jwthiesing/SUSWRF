"""filters.py: the same values as cupyx's ndimage, and one compiled kernel for every width."""
import unittest

from arhtmodelviewer import backend

try:
    import cupy as cp
    from cupyx.scipy import ndimage
    from arhtmodelviewer import filters
    GPU = not backend.is_cpu() and cp.cuda.runtime.getDeviceCount() > 0
except Exception:                                # noqa: BLE001 - no card, no CuPy
    GPU = False


@unittest.skipUnless(GPU, "needs a CUDA card or a Mac's GPU (ARHTMODELVIEWER_BACKEND=metal)")
class Filters(unittest.TestCase):
    def setUp(self):
        self.rs = cp.random.RandomState(7)

    def field(self, *shape):
        return self.rs.random_sample(shape).astype(cp.float32) * 80.0 - 20.0

    def test_extremes_are_exactly_ndimages(self):
        for shape, size in [((40, 61), 3), ((40, 61), 7), ((61, 40), 4), ((9, 70), 13), ((5, 6), 15), ((4, 30, 33), (1, 5, 5)), ((4, 9, 8), 3)]:
            a = self.field(*shape)
            for mine, theirs in [(filters.maximum_filter, ndimage.maximum_filter), (filters.minimum_filter, ndimage.minimum_filter)]:
                self.assertTrue(bool((mine(a, size=size) == theirs(a, size=size)).all()), (shape, size, theirs.__name__))

    def test_gaussian_matches_ndimage(self):
        for shape, sigma in [((50, 37), 1.0), ((50, 37), 3.3), ((6, 40), 5.0), ((3, 40, 41), (0.0, 1.0, 1.0))]:
            a = self.field(*shape)
            d = float(cp.abs(filters.gaussian_filter(a, sigma=sigma) - ndimage.gaussian_filter(a, sigma=sigma)).max())
            self.assertLess(d, 5e-5, (shape, sigma))             # of values up to 60

    def test_a_view_and_other_types(self):
        a = self.field(30, 40)
        self.assertTrue(bool((filters.maximum_filter(a[::2, 3:].T, size=5) == ndimage.maximum_filter(a[::2, 3:].T, size=5)).all()))
        b = a.astype(cp.float64)
        self.assertEqual(filters.gaussian_filter(b, sigma=1.0).dtype, cp.float64)
        self.assertTrue(bool((filters.maximum_filter(b, size=3) == ndimage.maximum_filter(b, size=3)).all()))

    @unittest.skipIf(GPU and backend.on_metal(), "watches CuPy's own compiler")
    def test_a_new_width_compiles_nothing(self):
        from cupy.cuda import compiler
        a = self.field(64, 64)
        filters.gaussian_filter(filters.maximum_filter(a, size=3), sigma=1.0)
        real, calls = compiler._compile_module_with_cache, []
        compiler._compile_module_with_cache = lambda *k, **kw: (calls.append(1), real(*k, **kw))[1]
        try:
            for n in (5, 9, 27):
                filters.minimum_filter(filters.maximum_filter(a, size=n), size=n + 2)
                filters.gaussian_filter(a, sigma=n / 2.7)
        finally:
            compiler._compile_module_with_cache = real
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
