"""The Metal runtime's tests, sync hazards above all (a Mac with Apple silicon; elsewhere all skipped).

A launch only reaches the GPU when a batch is full or somebody waits, so a CPU access that forgot to wait sees the old bytes
every time, not now and then."""
import copy, ctypes, gc, os, pickle, sys, threading, unittest
if sys.platform != "darwin":
    raise unittest.SkipTest("for a Mac")
os.environ["GPUWM_BINARY32"] = ""                                      # (kernels here say double when they mean it)
os.environ["ARHTMODELVIEWER_BACKEND"] = "metal"
import arhtmodelviewer
import cupy as cp
import cupyx
import numpy as np
from arhtmodelviewer.metal import arrays, kernels as K, rt

SRC = r'''
#define I (blockIdx.x*blockDim.x+threadIdx.x)
extern "C" __global__ void add(float* y, float a, int n) { int i = I; if (i < n) y[i] += a; }
extern "C" __global__ void copyto(const float* x, float* y, int n) { int i = I; if (i < n) y[i] = x[i]; }
extern "C" __global__ void slow(float* y, int n, int reps) { int i = I; if (i < n) { float v = 0; for (int k = 0; k < reps; ++k) v = v * 0.5f + 1.0f; y[i] += v > 1.5f ? 1.0f : 0.0f; } }
extern "C" __global__ void slowcopy(const float* x, float* y, int n, int reps) { int i = I; if (i < n) { float v = 0; for (int k = 0; k < reps; ++k) v = v * 0.5f + 1.0f; y[i] = x[i] + (v > 1.5f ? 0.0f : 1.0f); } }
extern "C" __global__ void setint(int* y, int a, int n) { int i = I; if (i < n) y[i] = a; }
'''
N = 5000
MOD = cp.RawModule(code=SRC)
F = {k: MOD.get_function(k) for k in ("add", "copyto", "slow", "slowcopy", "setint")}
f4, i4 = np.float32, np.int32


def launch(name, *args, n=N):
    before = K.LAUNCHED[name, "metal"]
    F[name](((n + 255) // 256,), (256,), args)
    assert K.LAUNCHED[name, "metal"] == before + 1, K.REASONS.get(name)


def pending(value=1.0, n=N):
    """An array of zeros the GPU still has to add ``value`` to."""
    y = cp.zeros(n, f4)
    launch("add", y, f4(value), i4(n), n=n)
    assert rt.lib().mr_pending()
    return y


#: every way for the CPU to read an array: f(array of ones) -> something equal to the second
READS = {
    "get": (lambda y: y.get(), np.ones(N)), "get out": (lambda y: y.get(out=np.empty(N, f4)), np.ones(N)), "asnumpy": (lambda y: cp.asnumpy(y), np.ones(N)),
    "float": (lambda y: float(y[7]), 1), "float of 1": (lambda y: float(y[3:4].item()), 1), "int": (lambda y: int(y[7]), 1), "bool": (lambda y: bool(y[7]), True), "bool of 1": (lambda y: bool(y[2:3].item()), True),
    "item": (lambda y: y.item(5), 1), "tolist": (lambda y: y.tolist(), [1.0] * N), "tobytes": (lambda y: y.tobytes(), np.ones(N, f4).tobytes()),
    "index": (lambda y: y[-1].get(), 1), "mask": (lambda y: y[np.arange(N) < 3].get(), [1, 1, 1]), "own mask": (lambda y: len(y[y > 0]), N), "fancy": (lambda y: y[[1, 2]].get(), [1, 1]),
    "iter": (lambda y: float(next(iter(y))), 1), "for": (lambda y: sum(float(v) for v in y[:5]), 5), "in": (lambda y: 1.0 in y, True), "repr": (lambda y: "1." in repr(y[:3]), True), "str": (lambda y: str(y[:2]), "[1. 1.]"), "format": (lambda y: f"{y[0]:.1f}", "1.0"),
    "sum": (lambda y: float(y.sum()), N), "max": (lambda y: float(y.max()), 1), "cp.sum": (lambda y: float(cp.sum(y)), N), "np.sum": (lambda y: float(np.sum(y)), N), "cp.max": (lambda y: float(cp.max(y)), 1), "any": (lambda y: bool(y.any()), True),
    "argmax": (lambda y: int((-y).argmax()), 0), "mean": (lambda y: float(y.mean()), 1), "reduce": (lambda y: float(cp.add.reduce(y)), N), "np reduce": (lambda y: float(np.add.reduce(y)), N), "accumulate": (lambda y: float(np.add.accumulate(y)[-1]), N),
    "+": (lambda y: (y + 1).get(), np.full(N, 2)), "r+": (lambda y: (1 + y).get(), np.full(N, 2)), "neg": (lambda y: (-y).get(), -np.ones(N)), "==": (lambda y: bool((y == 1).all()), True), "host + dev": (lambda y: (np.ones(N, f4) + y).get(), np.full(N, 2)),
    "cp.maximum": (lambda y: cp.maximum(y, 0.5).get(), np.ones(N)), "where=": (lambda y: cp.add(np.ones(N), 1, where=y > 0, out=cp.zeros(N)).get(), np.full(N, 2)), "cp.where": (lambda y: cp.where(y > 0, 5, 6).get(), np.full(N, 5)),
    "concatenate": (lambda y: cp.concatenate([y, y]).get(), np.ones(2 * N)), "np.stack": (lambda y: np.stack([y, y]).sum().item(), 2 * N), "isfinite all": (lambda y: bool(cp.isfinite(y).all()), True), "np.array_equal": (lambda y: np.array_equal(y, np.ones(N)), True),
    "copy": (lambda y: y.copy().get(), np.ones(N)), "copy.copy": (lambda y: copy.copy(y).get(), np.ones(N)), "deepcopy": (lambda y: copy.deepcopy(y).get(), np.ones(N)), "astype": (lambda y: y.astype(np.float64).get(), np.ones(N)), "pickle": (lambda y: pickle.loads(pickle.dumps(y)), np.ones(N)),
    "cp.array": (lambda y: cp.array(y).get(), np.ones(N)), "asarray dtype": (lambda y: cp.asarray(y, dtype=np.float64).get(), np.ones(N)), "ascontiguous": (lambda y: cp.ascontiguousarray(y[::2]).get(), np.ones(N // 2)), "asfortran": (lambda y: cp.asfortranarray(y.reshape(50, 100)).get(), np.ones((50, 100))),
    "ravel copies": (lambda y: y.reshape(50, 100).T.ravel().get(), np.ones(N)), "reshape copies": (lambda y: y.reshape(50, 100)[:, ::2].reshape(-1).get(), np.ones(N // 2)), "flatten": (lambda y: y.flatten().get(), np.ones(N)), "flat": (lambda y: float(next(y.flat)), 1),
    "view of view": (lambda y: y.reshape(50, 100)[3:9, 2:].T[4].get(), np.ones(6)), "as index": (lambda y: np.arange(9)[y[:2].astype(int).get()], [1, 1]),
    "memoryview": (lambda y: memoryview(y)[0], 1), "frombuffer": (lambda y: np.frombuffer(y, f4), np.ones(N)), "ctypes": (lambda y: ctypes.cast(y.ctypes.data, ctypes.POINTER(ctypes.c_float))[3], 1), "interface": (lambda y: y.__array_interface__ and np.ndarray.view(y, np.ndarray), np.ones(N)),
    "setitem dev": (lambda y: _set(cp.zeros(N, f4), y).get(), np.ones(N)), "set": (lambda y: _setm(cp.zeros(N, f4), y).get(), np.ones(N)), "copyto": (lambda y: _copyto(cp.zeros(N, f4), y).get(), np.ones(N)),
    "scipy": (lambda y: float(cupyx.scipy.ndimage.maximum_filter(y, 3)[4]), 1), "linalg": (lambda y: float(cp.linalg.norm(y[:4])), 2), "median": (lambda y: float(cp.median(y)), 1), "dot": (lambda y: float(y.dot(y)), N), "matmul": (lambda y: float(y @ y), N), "take": (lambda y: y.take([1]).get(), [1]),
    "stream": (lambda y: (cp.cuda.get_current_stream().synchronize(), np.ndarray.view(y, np.ndarray).copy())[1], np.ones(N)), "memcpy": (lambda y: _memcpy(y), np.ones(N)), "device sync": (lambda y: (cp.cuda.Device().synchronize(), np.ndarray.view(y, np.ndarray).copy())[1], np.ones(N)),
    "elementwise kernel": (lambda y: cp.ElementwiseKernel("float32 x", "float32 z", "z = x * 3")(y).get(), np.full(N, 3)),
}


def _set(a, y): a[:] = y; return a
def _setm(a, y): a.set(y); return a
def _copyto(a, y): cp.copyto(a, y); return a


def _memcpy(y):
    out = np.empty(N, f4)
    cp.cuda.runtime.memcpy(out.ctypes.data, y.data.ptr, y.nbytes, cp.cuda.runtime.memcpyDeviceToHost)
    return out


#: every way for the CPU to write one: f(array) leaves 2 everywhere
def _fill(y): y.fill(2)
def _sl(y): y[:] = 2
def _ell(y): y[...] = cp.full(N, 2, f4)
def _msk(y): y[y < 50] = 2
def _iadd(y): y += 0; y *= 0; y += 2
def _outp(y): cp.add(cp.ones(N, f4), 1, out=y)
def _npout(y): np.add(np.ones(N, f4), 1, out=y)
def _clip(y): cp.clip(np.full(N, 9, f4), 0, 2, out=y)
def _sumout(y): cp.full((2, N), 1, f4).sum(axis=0, out=y)
def _at(y): y[:] = 0; np.add.at(y, np.arange(N), 2)
def _scatter(y): y[:] = 0; cupyx.scatter_add(y, np.arange(N), 2)
def _put(y): y.put(np.arange(N), 2)
def _view(y): y.reshape(50, 100)[:] = 2
def _cpto(y): np.copyto(y, 2)
def _flat(y): y.flat = 2
def _memset(y): cp.cuda.runtime.memset(y.data.ptr, 0, y.nbytes); y += 2
def _ew(y): cp.ElementwiseKernel("float32 x", "float32 z", "z = x + 1")(cp.ones(N, f4), y)
WRITES = dict(fill=_fill, slice=_sl, ellipsis=_ell, mask=_msk, inplace=_iadd, out=_outp, np_out=_npout, clip=_clip, sum_out=_sumout, at=_at, scatter=_scatter, put=_put, view=_view, copyto=_cpto, flat=_flat, memset=_memset, elementwise=_ew)


class Hazards(unittest.TestCase):
    def tearDown(self):
        rt.sync()

    def test_read_after_launch(self):
        for name, (f, want) in READS.items():
            with self.subTest(name):
                got = f(pending())
                np.testing.assert_array_equal(got.get() if isinstance(got, cp.ndarray) else got, want)
                rt.sync()

    def test_write_after_launch(self):
        """The CPU's write must come after the launch before it, which must have seen the old values, and stay."""
        for name, f in WRITES.items():
            with self.subTest(name):
                y, seen = cp.full(N, 1, f4), cp.zeros(N, f4)
                launch("slowcopy", y, seen, i4(N), i4(20000))
                rt.flush()                                              # running now, or soon
                f(y)
                launch("add", y, f4(1), i4(N))
                np.testing.assert_array_equal(seen.get(), 1)
                np.testing.assert_array_equal(y.get(), 3)

    def test_guard_sees_every_read_the_hooks_announce(self):
        """With the guard on no announced access may need it: a fault is a hook that is missing."""
        rt.guard()
        try:
            for name, (f, want) in READS.items():
                with self.subTest(name):
                    y = pending()
                    n = rt.stats()["faults"]
                    got = f(y)
                    self.assertEqual(rt.stats()["faults"], n, "a hook is missing")
                    np.testing.assert_array_equal(got.get() if isinstance(got, cp.ndarray) else got, want)
                    rt.sync()
            for name, f in WRITES.items():
                with self.subTest(name):
                    y = cp.full(N, 1, f4)
                    launch("add", y, f4(1), i4(N))
                    n = rt.stats()["faults"]
                    f(y)
                    self.assertEqual(rt.stats()["faults"], n, "a hook is missing")
                    np.testing.assert_array_equal(y.get(), 2)
        finally:
            rt.guard(False)

    def test_guard_catches_what_no_hook_can(self):
        rt.guard()
        try:
            y = cp.zeros(N, f4)
            alias = np.asarray(y)                                       # NumPy asks nobody
            self.assertIs(type(alias), np.ndarray)
            launch("add", y, f4(1), i4(N))
            self.assertEqual(float(alias.sum()), N)
            h = np.zeros(N, f4)
            launch("add", y, f4(1), i4(N))
            h[:] = y                                                    # (a host array's own __setitem__; CuPy refuses this)
            self.assertEqual(float(h.sum()), 2 * N)
            x, z = cp.ones(N, f4), cp.zeros(N, f4)
            alias = np.asarray(x)
            launch("slowcopy", x, z, i4(N), i4(20000))
            self.assertEqual(float(alias[3]), 1)                        # the GPU only reads x: so may the CPU
            self.assertTrue(rt.lib().mr_pending())
            alias[:] = 7                                                # ... but not write
            np.testing.assert_array_equal(z.get(), 1)
            got = []
            launch("add", y, f4(1), i4(N))
            t = threading.Thread(target=lambda: got.append(float(np.ndarray.view(y, np.ndarray).sum())))
            t.start(); t.join()
            self.assertEqual(got, [3 * N])
        finally:
            rt.guard(False)

    def test_guard_lets_the_cpu_read_what_a_later_launch_only_reads(self):
        rt.guard()
        try:
            x, z = cp.zeros(N, f4), cp.zeros(N, f4)
            launch("add", x, f4(1), i4(N))
            rt.flush()
            for _ in range(5):
                launch("slowcopy", x, z, i4(N), i4(200000))             # the batch after the one that wrote x
            n = rt.stats()["faults"]
            self.assertEqual(float(x.sum()), N)
            self.assertEqual(rt.stats()["faults"], n)
            self.assertEqual(float(z.sum()), N)
        finally:
            rt.guard(False)

    def test_without_the_guard_an_alias_is_stale(self):
        """What the guard is for (and that these tests would notice a missed wait)."""
        y = cp.zeros(N, f4)
        alias = np.asarray(y)
        launch("add", y, f4(1), i4(N))
        self.assertEqual(float(alias.sum()), 0)
        rt.sync()
        self.assertEqual(float(alias.sum()), N)

    def test_views_and_shapes_do_not_wait(self):
        y = pending()
        n = rt.stats()["waits"]
        v = y.reshape(50, 100)[2:, ::2].T
        _ = v.shape, v.dtype, len(v), y[3:], y[None], y.data.ptr, y.nbytes, y.view(i4), y.flags.c_contiguous, y.reshape(50, 100)[3], cp.zeros_like(y), cp.empty_like(y), cp.asarray(y)
        self.assertEqual(rt.stats()["waits"], n)
        self.assertEqual(float(v.sum()), 48 * 50)

    def test_reading_what_the_gpu_only_reads_does_not_wait(self):
        x, z = cp.ones(N, f4), cp.zeros(N, f4)
        launch("copyto", x, z, i4(N))
        n = rt.stats()["waits"]
        self.assertEqual(float(x.sum()), N)
        self.assertEqual(rt.stats()["waits"], n)
        self.assertEqual(float(z.sum()), N)

    def test_every_numpy_method_is_known(self):
        names = {k for k, v in np.ndarray.__dict__.items() if callable(v) or isinstance(v, property) or hasattr(v, "__get__")}
        self.assertEqual(names - arrays.METADATA - arrays.BY_HAND - arrays.READS - arrays.WRITES, set())

    def test_order_across_batches(self):
        a, b = cp.zeros(N, f4), cp.zeros(N, f4)
        for k in range(200):                                            # over several command buffers
            launch("add", a, f4(1), i4(N)); launch("copyto", a, b, i4(N)); launch("copyto", b, a, i4(N))
        np.testing.assert_array_equal(a.get(), 200)
        self.assertGreater(rt.stats()["commits"], 5)

    def test_threads(self):
        bad = []

        def work(k):
            for r in range(40):
                y = cp.zeros(N, f4)
                for _ in range(5):
                    launch_quiet("add", y, f4(k), i4(N))
                if not (y.get() == 5 * k).all():
                    bad.append((k, r))
        def launch_quiet(name, *args): F[name]((20,), (256,), args)
        ts = [threading.Thread(target=work, args=(k,)) for k in range(1, 5)]
        [t.start() for t in ts]; [t.join() for t in ts]
        self.assertEqual(bad, [])


    def test_syncs_of_a_model_step(self):
        """A step's shape (kernels, slices, one health check) costs one wait, and rt.stats() counts it."""
        y, z = cp.zeros(N, f4), cp.zeros(N, f4)
        s = rt.stats()
        for _ in range(30):
            launch("add", y, f4(1), i4(N)); launch("copyto", y, z, i4(N)); z.reshape(50, 100)[0] = 0
        self.assertEqual(float(z.max()), 30)
        self.assertEqual(rt.stats()["waits"] - s["waits"], 1)
        self.assertEqual(rt.stats()["launches"] - s["launches"], 92)     # (the check's two among them)


class Ops(unittest.TestCase):
    """The plain operations on the GPU against NumPy's own bits."""
    rng = np.random.default_rng(3)

    def field(self, shape, dtype=f4, special=True):
        if dtype == np.bool_:
            return self.rng.random(shape) > 0.5
        if np.dtype(dtype).kind in "iu":
            return self.rng.integers(-1000 if np.dtype(dtype).kind == "i" else 0, 1000, shape).astype(dtype)
        a = (self.rng.standard_normal(shape) * 10.0 ** self.rng.integers(-6, 7, shape)).astype(dtype)
        if special:
            a.flat[::17], a.flat[::31], a.flat[::37], a.flat[::41] = np.nan, np.inf, -np.inf, 0.0
        return a

    def busy(self, a):
        """a's copy that the GPU still has to write"""
        d, z = cp.asarray(a), cp.empty(a.shape, a.dtype)
        name = {1: "uchar", 2: "ushort", 4: "uint", 8: "ulong"}[a.dtype.itemsize]
        self.assertTrue(cp._arrays.ops._run("test", "a", [d], z, [name], bits=True) if a.size >= cp._arrays.ops.GPU_ALONE else self.force(d, z, name))
        return z

    def force(self, d, z, name):
        ops, n = cp._arrays.ops, cp._arrays.ops.GPU_ALONE
        ops.GPU_ALONE = 0
        try:
            return ops._run("test", "a", [d], z, [name], bits=True)
        finally:
            ops.GPU_ALONE = n

    def check(self, f, *arrays, same=True, gpu=True, rel=0.0):
        ops = cp._arrays.ops
        want = [a.copy() for a in arrays]
        with np.errstate(all="ignore"):
            w = f(np, *want)
        dev = [self.busy(a) for a in arrays]
        n, waits = sum(ops.DONE.values()), rt.stats()["waits"]
        g = f(cp, *dev)
        if gpu:
            self.assertGreater(sum(ops.DONE.values()), n, "NumPy did it")
            self.assertEqual(rt.stats()["waits"], waits, "it waited")
        for a, b in [*zip(dev, want), *([(g, w)] if isinstance(w, np.ndarray) else [])]:
            a = a.get()
            self.assertEqual((a.dtype, a.shape), (b.dtype, b.shape))
            if rel:
                np.testing.assert_allclose(a, b, rtol=rel)
            else:
                np.testing.assert_array_equal(a, b)
        rt.sync()

    def test_arithmetic(self):
        x, y, p = self.field((7, 20, 30)), self.field((7, 20, 30)), self.field((20, 1))
        for name, f in {
            "add": lambda m, a, b: a + b, "sub": lambda m, a, b: a - b, "mul": lambda m, a, b: a * b, "div": lambda m, a, b: a / b, "neg": lambda m, a, b: -a, "abs": lambda m, a, b: abs(a),
            "scalar": lambda m, a, b: 2 * a + 0.1, "f4 scalar": lambda m, a, b: a * f4(0.3), "rdiv": lambda m, a, b: 1.0 / a, "sqrt": lambda m, a, b: m.sqrt(a), "square": lambda m, a, b: m.square(a), "max": lambda m, a, b: m.maximum(a, b), "min": lambda m, a, b: m.minimum(a, 0.5),
            "clip": lambda m, a, b: m.clip(a, -1.0, 1.0), "clip method": lambda m, a, b: a.clip(-1, b), "lt": lambda m, a, b: a < b, "ge": lambda m, a, b: a >= 0, "ne": lambda m, a, b: a != b, "finite": lambda m, a, b: m.isfinite(a), "nan": lambda m, a, b: m.isnan(a),
            "logic": lambda m, a, b: (a > 0) & ~(b > 0) | m.logical_and(a < 1, b < 1), "where": lambda m, a, b: m.where(a > b, a, b), "where scalar": lambda m, a, b: m.where(a > b, a, 0.0),
            "view": lambda m, a, b: a[1:-1, ::2, ::-1] * b[1:-1, 1::2, :], "T": lambda m, a, b: a.T + b.T, "broadcast": lambda m, a, b: a * b[0] + b[:, 3:4, 5:6], "None": lambda m, a, b: a[0, :, None, :] - b[0, None, :, :1] if False else a[0, None, :] - b[1:3]}.items():
            with self.subTest(name), np.errstate(all="ignore"):
                self.check(f, x, y)
        self.check(lambda m, a, b: a + b, x[0], p)
        self.check(lambda m, a, b: a + b * 3 - 7, self.field(500, i4), self.field(500, i4))

    def test_close_functions(self):
        x = np.abs(self.field((50, 60), special=False)) + 1e-3
        self.check(lambda m, a: m.power(a, f4(0.2857)), x, rel=2e-6)
        self.check(lambda m, a: a ** 2.5, x[:10] % 50 + 1, rel=2e-6)
        self.check(lambda m, a: m.exp(-a), x % 20, rel=1e-6)
        self.check(lambda m, a: m.log(a + 2), x, rel=1e-6)

    def test_gamma(self):
        """tgammaf, which Metal lacks and shim.metal has (NSSL's microphysics): the exact value to one unit of the last place, and C's special values."""
        import math
        rng = np.random.default_rng(3)
        x = np.concatenate([np.arange(1, 1200) * f4(0.01), rng.uniform(1e-3, 35.04, 60000), -rng.uniform(1e-3, 34, 30000), 10.0 ** rng.uniform(-37, 0, 5000),
                            np.arange(1, 36), [35.04, 0.5, -0.5, 1e-30]]).astype(f4)
        special = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, -1, -2, -41, -50, 35.05, 36, 1e30, -50.5, -1e9], f4)
        both = np.concatenate([x, special])
        out = cp.empty(both.size, f4)
        k = cp.RawModule(code='extern "C" __global__ void gam(const float* x, float* y, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; '
                              'if (i < n) y[i] = tgammaf(x[i]); }').get_function("gam")
        k(((both.size + 63) // 64,), (64,), (cp.asarray(both), out, np.int32(both.size)))
        self.assertNotIn("gam", K.REFUSED)
        got = cp.asnumpy(out)
        e = np.array([math.gamma(v) if v > 0 or v != int(v) else np.nan for v in x.tolist()])
        normal = np.abs(e) > 1.2e-38
        off = np.abs(got[:x.size] - e)[normal] / np.spacing(np.abs(e[normal]).astype(f4))
        self.assertLess(off.max(), 1.0)
        self.assertLess(np.abs(got[:x.size][~normal]).max(initial=0), 1.3e-38)
        np.testing.assert_array_equal(got[x.size:], np.array([np.inf, -np.inf, np.inf] + [np.nan] * 6 + [np.inf] * 3 + [0, np.nan], f4))

    def test_assignment(self):
        def s1(m, a, b): a[1:3, :, ::3] = b[1:3, :, ::3]
        def s2(m, a, b): a[...] = 3
        def s3(m, a, b): a[:, 0] = b[:, 1]
        def s4(m, a, b): a[2] = b[0, :1]
        def s5(m, a, b): a[a > 0] = 0
        def s6(m, a, b): a[0, 0] = f4(9); a[:, :, -1] = a[:, :, 0]
        def s7(m, a, b): m.copyto(a, b)
        def s8(m, a, b): a.fill(np.nan)
        def s9(m, a, b): a += b; a *= 2; a -= b[0]; a /= 3
        def s10(m, a, b): m.add(a, b, out=a); m.multiply(a, 2.0, out=b)
        def s11(m, a, b): a[1, 2, 3] = 5
        def s12(m, a, b): a[:] = b.astype(i4) if m is np and False else 1.5
        def s13(m, a, b): a[:, ::-1] = b
        for f in (s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13):
            with self.subTest(f.__name__), np.errstate(all="ignore"):
                self.check(f, self.field((5, 9, 12)), self.field((5, 9, 12)))
        for dt in (np.bool_, np.int8, np.int16, i4, np.int64, np.float64, np.uint8, np.float16):
            with self.subTest(dt):
                self.check(s3, self.field((5, 9, 12), dt, False), self.field((5, 9, 12), dt, False))
                self.check(lambda m, a: a.copy(), self.field((5, 9, 12), dt, False))
        self.check(lambda m, a: a.astype(f4), self.field((5, 9), i4))
        self.check(lambda m, a: a.astype(f4), self.field((5, 9), np.bool_))
        self.check(lambda m, a: m.ascontiguousarray(a[:, ::2]), self.field((5, 9)))

    def test_joins_and_rolls(self):
        a, b = self.field((5, 9, 12)), self.field((5, 9, 3))
        self.check(lambda m, a, b: m.concatenate([a, b, a[..., :1]], axis=2), a, b)
        self.check(lambda m, a, b: m.concatenate([m.ravel(a[..., ::-1]), m.ravel(b[:, 2:4])]), a, b)
        self.check(lambda m, a, b: m.stack([a[0], a[3]]), a, b)
        for shift, axis in ((1, 1), (-2, 0), (0, 2), (30, -1)):
            self.check(lambda m, a: m.roll(a, shift, axis=axis), a)
        self.check(lambda m, a: a[:, 1:7, ::2].reshape(5, 2, 3, 3, 2), a, gpu=False)      # (a view)
        self.check(lambda m, a: a.transpose(1, 0, 2).reshape(9, 60), a)
        self.check(lambda m, a, b: m.concatenate([a, b.astype(np.float64)], axis=2), a, b, gpu=False)
        self.check(lambda m, a: m.roll(a, 3), a, gpu=False)

    def test_reductions(self):
        for shape in ((3,), (7, 9), (2048,), (2049,), (51, 96, 97), (64, 200, 210)):
            for special in (False, True):
                a = self.field(shape, special=special)
                for f in ("max", "min"):
                    with self.subTest(f, shape=shape, special=special):
                        self.check(lambda m, a: np.asarray(getattr(a, f)()) if m is np else getattr(a, f)(), a)
            for p in (0.0, 1.0, 0.5):
                b = self.rng.random(shape) < p
                if p == 1.0:
                    c = b.copy(); c.flat[-1] = False
                    self.check(lambda m, a: np.asarray(a.all()) if m is np else a.all(), c)
                for f in ("all", "any"):
                    self.check(lambda m, a: np.asarray(getattr(a, f)()) if m is np else getattr(a, f)(), b)
        a = self.field((5, 9, 12), special=False)
        for axis in (0, 1, -1, (0, 1), (0, 2), (1, 2)):
            self.check(lambda m, a: a.max(axis=axis), a)
            self.check(lambda m, a: a[:, ::2, 1:].min(axis=axis), a)
        pos = np.abs(a) + 1
        self.check(lambda m, a: a[:, :6].reshape(5, 2, 3, 4, 3).mean(axis=(-3, -1)), pos, rel=1e-6)
        self.check(lambda m, a: a[..., ::3].mean(axis=1), pos, rel=1e-6)
        self.check(lambda m, a: np.asarray(a.mean()) if m is np else a.mean(), pos, gpu=False)
        self.check(lambda m, a: a.max(axis=1, keepdims=True), a, gpu=False)

    def test_matrix_product(self):
        W, a = np.abs(self.field((7, 5), special=False)), np.abs(self.field((5, 400), special=False))
        self.check(lambda m, W, a: W @ a, W, a, rel=2e-6)
        self.check(lambda m, W, a: W @ a.astype(np.float64), W, a, gpu=False, rel=1e-6)
        self.check(lambda m, W, a: W[:, ::2] @ a[:3], W, a, gpu=False, rel=2e-6)

    def test_overlap_and_types_numpy_keeps(self):
        def o1(m, a): a[1:] = a[:-1]
        def o2(m, a): a[::-1] = a
        def o3(m, a): m.add(a[1:], a[:-1], out=a[1:])
        for f in (o1, o2, o3):
            with self.subTest(f.__name__):
                self.check(f, self.field(300, special=False), gpu=False)
        self.check(lambda m, a: a * np.float64(0.1), self.field(300), gpu=False)
        self.check(lambda m, a: a.astype(np.float64) + 1e-9, self.field(300), gpu=False)
        self.check(lambda m, a: a / 7, self.field(300, i4), gpu=False)
        self.check(lambda m, a: a + f4(0.5), self.field(300, i4), gpu=False)

    def test_a_chain_waits_once(self):
        """What a model step does between kernels: slices, fills, arithmetic.  One wait, at the read."""
        y = pending()
        n = rt.stats()["waits"]
        a = y.reshape(50, 100)
        for _ in range(20):
            a[1:-1] = a[1:-1] * 0.5 + a[2:] * 0.25 + a[:-2] * 0.25
            a[0] = a[1]; a[-1] = a[-2]; a[:, 0] = 1
            launch("add", y, f4(0), i4(N))
        self.assertEqual(rt.stats()["waits"], n)
        np.testing.assert_array_equal(y.get(), 1)
        self.assertEqual(rt.stats()["waits"], n + 1)

    def test_memory_reused_while_the_gpu_has_it(self):
        y = pending()
        for _ in range(300):
            y = y + 1                                                   # each result may take the block of one the GPU has not read yet
        self.assertEqual(float(y[0]), 301)
        self.assertEqual(float(y.min()), 301)

    def test_elementwise_kernels(self):
        k = cp.ElementwiseKernel("T x, raw T r, float32 s, int32 n", "T z, bool b", "z = x * s + r[i % n]; b = z > 1", name="metal_ew_test")
        x, r = self.field((40, 30), special=False), self.field(7, special=False)
        z, b = k(self.busy(x), self.busy(r), 2.0, 7)
        self.assertEqual(K.LAUNCHED["metal_ew_test", "metal"], 1, K.REASONS.get("metal_ew_test"))
        want = x * f4(2) + r[np.arange(1200) % 7].reshape(40, 30)
        np.testing.assert_array_equal(z.get(), want)
        np.testing.assert_array_equal(b.get(), want > 1)
        z, b = k(self.busy(x)[:, ::3], cp.asarray(r), 2.0, 7)
        np.testing.assert_array_equal(z.get(), x[:, ::3] * f4(2) + r[np.arange(400) % 7].reshape(40, 10))
        self.assertEqual(K.LAUNCHED["metal_ew_test", "metal"], 2, K.REASONS.get("metal_ew_test"))


class Memory(unittest.TestCase):
    def test_freed_memory_waits_for_the_gpu(self):
        """An array dropped while the GPU still writes it: nobody may be given its memory before."""
        for _ in range(30):
            y = cp.zeros(N, f4)
            p = y.data.ptr
            launch("slow", y, i4(N), i4(20000))
            rt.flush()
            del y; gc.collect()
            with rt.POOL:
                new = [np.zeros(N, f4) for _ in range(4)]               # plain arrays: no hooks look after these
            if rt.lib().mr_pending():
                self.assertNotIn(p, [a.ctypes.data for a in new])
            rt.sync()
            self.assertTrue(all((a == 0).all() for a in new))

    def test_reuse_and_trim(self):
        cp.get_default_memory_pool().free_all_blocks()
        n = rt.stats()["buffers"]
        for _ in range(20):
            a = cp.zeros(3 << 20, f4); a[:] = 1; del a
        self.assertLessEqual(rt.stats()["buffers"] - n, 1)
        cp.get_default_memory_pool().free_all_blocks()
        self.assertEqual(rt.stats()["waiting_bytes"], 0)

    def test_everything_made_here_is_in_the_pool(self):
        a = cp.ones((40, 50), f4)
        for name, x in dict(add=a + 1, copy=a.copy(), T=a.T, sum=a.sum(), where=cp.where(a > 0, a, 0), cat=cp.concatenate([a, a]), rnd=cp.random.rand(5, 5), arr=cp.asarray(np.ones(9)), lin=cp.linspace(0, 1, 9),
                            idx=a[a > 0], nz=a.nonzero()[0], ast=a.astype("f8"), bc=cp.broadcast_to(a, (3, 40, 50)), rs=cp.random.RandomState(1).standard_normal(5, dtype=f4), empty_f=cp.zeros((4, 5), f4, "F"), full=cp.full(5, 1.0), ar=cp.arange(5)).items():
            with self.subTest(name):
                self.assertIs(type(x), cp.ndarray)
                self.assertTrue(rt.lib().mr_owns(x.data.ptr))
        self.assertIs(type(a.get()), np.ndarray)
        self.assertFalse(rt.lib().mr_owns(a.get().ctypes.data))

    def test_large_arrays_are_spread_over_the_cache(self):
        self.assertGreater(len({cp.zeros(1 << 17, f4).data.ptr % 16384 for _ in range(6)} | {x.data.ptr % 16384 for x in [cp.zeros(1 << 17, f4) for _ in range(6)]}), 4)


TABLE = r'''
extern "C" __global__ void viatable(const float* const* tab, float* out, int nf, int n) {
    int i = blockIdx.x*blockDim.x+threadIdx.x; if (i < n) { float s = 0; for (int f = 0; f < nf; ++f) s += tab[f][i]; out[i] = s; } }
'''
CPU_ONLY = r'''
extern "C" __global__ void dbl(double* y, int n) { int i = blockIdx.x*blockDim.x+threadIdx.x; if (i < n) y[i] = y[i] + 1.0 / 3.0; }
'''
BLOCKS = r'''
extern "C" __global__ void blocksum(const float* x, float* out, int n) {
    __shared__ float s[64]; int i = blockIdx.x*blockDim.x+threadIdx.x; s[threadIdx.x] = i < n ? x[i] : 0.0f; __syncthreads();
    if (threadIdx.x == 0) { float t = 0; for (int k = 0; k < 64; ++k) t += s[k]; out[blockIdx.x] = t; } }
'''


ROWS = r'''
struct Rows { unsigned long long rows[4][3]; };
extern "C" __global__ void rowadd(const Rows t) {
    const unsigned long long* row = t.rows[blockIdx.y]; unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= row[2]) return; const float* s = (const float*)row[0]; float* d = (float*)row[1]; d[i] += s[i]; }
'''
ODD = r'''
struct Odd { float f[32]; int n; };
extern "C" __global__ void odd(float* y, const Odd p, float last) { int i = blockIdx.x*blockDim.x+threadIdx.x; if (i < p.n) y[i] = p.f[31] + last; }
'''
VARS = r'''
__device__ float shared_dt = 2.0f;
extern "C" __global__ void set_dt(float v) { if (threadIdx.x == 0 && blockIdx.x == 0) shared_dt = v; }
extern "C" __global__ void use_dt(float* y, int n) { int i = blockIdx.x*blockDim.x+threadIdx.x; if (i < n) y[i] += shared_dt; }
'''
BIG = r'''
extern "C" __global__ void bigshared(const float* x, float* out, int m) {
    extern __shared__ float s[]; int t = threadIdx.x; for (int k = 0; k < m; ++k) s[k * blockDim.x + t] = x[blockIdx.x] + k; __syncthreads();
    float v = 0; for (int k = 0; k < m; ++k) v += s[k * blockDim.x + (t + 1) % blockDim.x]; out[blockIdx.x * blockDim.x + t] = v; }
'''


class Launching(unittest.TestCase):
    def test_struct_of_addresses(self):
        """ArWen's bookkeeping kernels: rows of (source, target, count) in a struct that arrives as plain bytes."""
        f = cp.RawModule(code=ROWS).get_function("rowadd")
        xs, ys = [pending(k + 1.0) for k in range(4)], [cp.zeros(N, f4) for _ in range(4)]
        rows = np.array([(x.data.ptr, y.data.ptr, N) for x, y in zip(xs, ys)], np.uint64)
        table = rows.reshape(-1).view(np.dtype(("V", rows.nbytes)))
        f((20, 4), (256,), (table,))
        self.assertEqual(K.LAUNCHED["rowadd", "metal"], 1, K.REASONS)
        ys[0] += 100
        np.testing.assert_array_equal([y.get() for y in ys], np.repeat([[101], [2], [3], [4]], N, 1))
        h = np.zeros(N, f4)                                             # an address the GPU does not know: refused, and run where it is right
        rows[2, 1] = h.ctypes.data
        f((20, 4), (256,), (rows.reshape(-1).view(np.dtype(("V", rows.nbytes))),))
        self.assertEqual(K.LAUNCHED["rowadd", "cpu"], 1)
        np.testing.assert_array_equal(h, 3)

    def test_table_with_an_unknown_address(self):
        f = cp.RawModule(code=TABLE).get_function("viatable")
        n = K.LAUNCHED["viatable", "cpu"]
        a, h, out = pending(), np.ones(N, f4), cp.zeros(N, f4)
        f((20,), (256,), (cp.asarray(np.array([a.data.ptr, h.ctypes.data], np.uint64)), out, i4(2), i4(N)))
        self.assertEqual(K.LAUNCHED["viatable", "cpu"], n + 1)
        np.testing.assert_array_equal(out.get(), 2)

    def test_struct_of_132_bytes(self):
        f = cp.RawModule(code=ODD).get_function("odd")
        p = np.zeros((), np.dtype([("f", f4, 32), ("n", i4)])); p["f"][31] = 7; p["n"] = N
        self.assertEqual(p.nbytes, 132)
        y = cp.zeros(N, f4)
        f((20,), (256,), (y, p, f4(0.5)))
        self.assertEqual(K.LAUNCHED["odd", "metal"], 1, K.REASONS)
        np.testing.assert_array_equal(y.get(), 7.5)

    def test_module_variables(self):
        m = cp.RawModule(code=VARS)
        y = cp.zeros(N, f4)
        use, put = m.get_function("use_dt"), m.get_function("set_dt")
        use((20,), (256,), (y, i4(N))); put((1,), (1,), (f4(5),)); use((20,), (256,), (y, i4(N))); put((1,), (1,), (f4(1),)); use((20,), (256,), (y, i4(N)))
        self.assertEqual((K.LAUNCHED["use_dt", "metal"], K.LAUNCHED["set_dt", "metal"]), (3, 2), K.REASONS)
        np.testing.assert_array_equal(y.get(), 2 + 5 + 1)
        want, K.WANT[:] = list(K.WANT), ["all", "-set_dt"]              # one of them kept on the CPU keeps the others there
        try:
            m, y = cp.RawModule(code=VARS), cp.zeros(N, f4)
            m.get_function("use_dt")((20,), (256,), (y, i4(N))); m.get_function("set_dt")((1,), (1,), (f4(5),)); m.get_function("use_dt")((20,), (256,), (y, i4(N)))
        finally:
            K.WANT[:] = want
        self.assertEqual((K.LAUNCHED["use_dt", "cpu"], K.LAUNCHED["set_dt", "cpu"]), (2, 1))
        np.testing.assert_array_equal(y.get(), 2 + 5)

    def test_shared_memory_over_32_kb(self):
        f = cp.RawModule(code=BIG).get_function("bigshared")
        for m, where in ((8, "within"), (100, "over")):
            x, out = cp.arange(6, dtype=f4), cp.zeros(6 * 128, f4)
            f((6,), (128,), (x, out, i4(m)), shared_mem=m * 128 * 4)
            np.testing.assert_array_equal(out.get().reshape(6, 128), np.repeat((np.arange(6) * m + m * (m - 1) / 2)[:, None], 128, 1), where)
        self.assertEqual(K.LAUNCHED["bigshared", "metal"], 2, K.REASONS)

    def test_index_in_a_helper(self):
        """the thread's position worked out in a helper, as Noah and Thompson's sedimentation do"""
        f = cp.RawModule(code=r'''__device__ static void put(float* y, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = i + 1; }
            extern "C" __global__ void viahelper(float* y, int n) { put(y, n); }''').get_function("viahelper")
        y = cp.zeros(N, f4)
        f((157,), (32,), (y, i4(N)))
        self.assertEqual(K.LAUNCHED["viahelper", "metal"], 1, K.REASONS)
        np.testing.assert_array_equal(y.get(), np.arange(N) + 1)

    def test_noah_stays_on_the_processor(self):
        """Apple's compiler gets it wrong (docs/METAL.md), whatever the accuracy check's record says"""
        f = cp.RawModule(code=SRC.replace("void add(", "void noah_column(")).get_function("noah_column")
        self.assertIsNone(f._pipe)
        y, before = pending(), K.LAUNCHED["noah_column", "cpu"]
        f((20,), (256,), (y, f4(1), i4(N)))
        self.assertEqual((K.LAUNCHED["noah_column", "cpu"], K.LAUNCHED["noah_column", "metal"]), (before + 1, 0))
        np.testing.assert_array_equal(y.get(), 2)

    def test_one_array_as_two_arguments(self):
        y = pending()
        launch("copyto", y, y, i4(N))
        launch("slowcopy", y, y, i4(N), i4(10))
        np.testing.assert_array_equal(y.get(), 1)

    def test_table_of_addresses(self):
        f = cp.RawModule(code=TABLE).get_function("viatable")
        xs = [pending(k + 1.0) for k in range(5)]
        tab, out = cp.asarray(np.array([x.data.ptr for x in xs], np.uint64)), cp.zeros(N, f4)
        f((20,), (256,), (tab, out, i4(5), i4(N)))
        self.assertEqual(K.LAUNCHED["viatable", "metal"], 1, K.REASONS)
        xs[0] += 100                                                   # an array only the table names: this write must wait
        np.testing.assert_array_equal(out.get(), 15)
        self.assertEqual(int(tab[0]), xs[0].data.ptr)

    def test_shared_memory_and_barrier(self):
        f = cp.RawModule(code=BLOCKS).get_function("blocksum")
        x, out = cp.arange(640, dtype=f4), cp.zeros(10, f4)
        f((10,), (64,), (x, out, i4(640)))
        self.assertEqual(K.LAUNCHED["blocksum", "metal"], 1, K.REASONS)
        np.testing.assert_array_equal(out.get(), np.arange(640).reshape(10, 64).sum(1))

    def test_cpu_kernel_between_gpu_kernels(self):
        f = cp.RawModule(code=SRC).get_function("add")
        f._pipe = None                                                  # the same kernel, sent to the CPU
        y, z = cp.zeros(N, f4), cp.zeros(N, f4)
        for _ in range(10):
            launch("add", y, f4(1), i4(N)); f((20,), (256,), (y, f4(1), i4(N))); launch("copyto", y, z, i4(N))
        np.testing.assert_array_equal(z.get(), 20)

    def test_double(self):
        """binary64 left in a kernel: software words on the GPU, and said so"""
        f = cp.RawModule(code=CPU_ONLY).get_function("dbl")
        y = cp.zeros(N, np.float64)
        f((20,), (256,), (y, i4(N)))
        self.assertEqual(K.LAUNCHED["dbl", "metal"], 1, K.REASONS)
        self.assertIn("dbl", K.SOFT64)
        self.assertIn("software binary64: dbl", K.report())
        np.testing.assert_array_equal(y.get(), 1 / 3)

    def test_memory_from_elsewhere_runs_on_the_cpu(self):
        h = np.zeros(N, f4)
        F["add"]((20,), (256,), (h, f4(1), i4(N)))
        np.testing.assert_array_equal(h, 1)

    def test_other_routes(self):
        y = cp.zeros(N, f4)
        cp.RawKernel(SRC, "add")((20,), (256,), (y, f4(1), i4(N)))
        from cupy.cuda import compiler, function
        m = function.Module(); m.load(compiler.compile_using_nvrtc(SRC)[0]); m.get_function("add")((20,), (256,), (y.data, f4(1), i4(N)))
        np.testing.assert_array_equal(y.get(), 2)
        with self.assertRaises(AttributeError):
            MOD.get_function("nothing")

    def test_offsets_and_empty(self):
        y = cp.zeros(N, f4)
        launch("add", y[100:], f4(1), i4(10))
        launch("add", y[:0], f4(1), i4(0))
        self.assertEqual((float(y.sum()), float(y[100:110].sum())), (10, 10))

    def test_verify(self):
        K.VERIFY = True
        try:
            y = cp.zeros(N, f4); launch("add", y, f4(1), i4(N))
        finally:
            K.VERIFY = False
        self.assertEqual(float(y.sum()), N)
        self.assertEqual((K.VERIFIED["add"]["launches"], K.VERIFIED["add"]["max_rel"]), (1, 0))

class Translation(unittest.TestCase):
    """cu2msl.py's rewrites, and that Metal still takes every kernel it took."""
    MIX = r'''
template<int N> __device__ float power(float x) { if constexpr (N > 1) return x * power<N - 1>(x); else return x; }
__device__ float half_of(float x) { return __fdiv_rn(x, 2.0f); }
extern "C" __global__ void divide(const float* x, const float* y, float* q, float* c, int n) {
    int i = blockIdx.x*blockDim.x+threadIdx.x; if (i >= n) return;
    q[i] = x[i] / y[i];
    float a = x[i]; a /= 0.27316e+3f; c[i] = a; c[n + i] = x[i] / 3.0f; c[2 * n + i] = __fdiv_rn(x[i], y[i] * 1.0f);
    c[3 * n + i] = power<3>(half_of(4.0f)) + (float)(i / 7) + (float)(n / (int)sizeof(float)) + __fdiv_rn(n > 0, 2); }
extern "C" __global__ void either(float* y, const float* x, int moist, int vorder, size_t stride, int n) {
    size_t i = blockIdx.x*blockDim.x+threadIdx.x; if (i >= (size_t)n) return;
    y[i * stride] = moist ? x[i] * (float)vorder : -x[i]; }
extern "C" __global__ void masked(float* y, int ncloud, int n) { ncloud &= 15; int i = blockIdx.x*blockDim.x+threadIdx.x; if (i < n) y[i] += ncloud; }
extern "C" __global__ void diff6(float* y, float coef, int n) { int i = blockIdx.x*blockDim.x+threadIdx.x; if (i < n) y[i] += coef * 2.0f; }
'''

    def test_division(self):
        """a third of the cost of Apple's precise division, and its bits (cc_quotient)"""
        rng = np.random.default_rng(3); n = 1 << 20
        x, y = ((rng.uniform(1, 2, n) * 2.0 ** rng.integers(-40, 40, n) * rng.choice([-1, 1], n)).astype(f4) for _ in range(2))
        x[:n // 4] *= f4(1e-20)                                        # tiny numerators; quotients stay normal numbers
        y[:n // 4] = np.abs(y[:n // 4]) * f4(1e-12)
        x[-1], y[-1] = f4(float.fromhex("0x1.f9188cp+16")), f4(float.fromhex("0x1.06ce5cp+20"))      # all but halfway between two numbers
        odd = np.array([0.0, -0.0, 1.0, -2.0, np.inf, -np.inf, np.nan, 1e30], f4)
        x[1000:1064], y[1000:1064] = np.repeat(odd, 8), np.tile(odd, 8)
        f = cp.RawModule(code=self.MIX).get_function("divide")
        q, c = cp.zeros(n, f4), cp.zeros(4 * n, f4)
        f((n // 256,), (256,), (cp.asarray(x), cp.asarray(y), q, c, i4(n)))
        self.assertEqual(K.LAUNCHED["divide", "metal"], 1, K.REASONS)
        q, c = q.get(), c.get().reshape(4, n)
        with np.errstate(all="ignore"):
            for got, want in ((q, x / y), (c[0], x / f4(273.16)), (c[1], x / f4(3)), (c[2], x / y)):
                tiny = np.abs(want) < 2.0 ** -126                      # (Apple GPUs flush subnormal numbers)
                np.testing.assert_array_equal(np.where(tiny, 0, got), np.where(tiny, 0, want))
                self.assertTrue((np.signbit(got) == np.signbit(want))[np.isfinite(want)].all())
        np.testing.assert_array_equal(c[3], 8.5 + (np.arange(n) // 7).astype(f4) + n // 4)

    def test_switches(self):
        """a small whole number's value goes into the text, one build for each set of them; larger ones and long ones are read"""
        f = cp.RawModule(code=self.MIX).get_function("either")
        x = cp.arange(N, dtype=f4)
        for moist, vorder, want in ((0, 3, -1), (1, 3, 3), (1, 5, 5), (1, 500, 500), (1, -2, -2), (0, 3, -1)):
            y = cp.zeros(2 * N, f4)
            f(((N + 255) // 256,), (256,), (y, x, i4(moist), i4(vorder), np.uint64(2), i4(N)))
            np.testing.assert_array_equal(y.get()[::2], want * np.arange(N, dtype=f4))
        self.assertEqual(len(f._pipe.builds), 4)
        self.assertEqual([n for _, n in f._pipe.switches], ["moist", "vorder", "n"])
        self.assertEqual(K.LAUNCHED["either", "cpu"], 0)
        self.assertEqual(cp.RawModule(code=self.MIX).get_function("masked")._pipe.switches, [(2, "n")])      # (it writes to the other)

    def test_a_filter_of_strength_0_is_not_launched(self):
        f = cp.RawModule(code=self.MIX).get_function("diff6")
        y = pending(); before = K.LAUNCHED["diff6", "metal"]
        for coef in (0.0, 3.0, 0.0):
            f((20,), (256,), (y, f4(coef), i4(N)))
        self.assertEqual((K.LAUNCHED["diff6", "metal"] - before, K.LAUNCHED["diff6", "idle"]), (1, 2))
        np.testing.assert_array_equal(y.get(), 7)

    def test_no_call_is_left(self):
        """real calls went wrong while other programs used the GPU (docs/METAL.md)"""
        from arhtmodelviewer.metal import translate
        t = translate.spec(self.MIX, (), "divide")["msl"]
        self.assertNotIn("noinline", t)
        self.assertLess(t.index("attribute push(__attribute__((always_inline))"), t.index("power"))
        self.assertLess(t.rindex("half_of(float x)"), t.index("attribute pop"))
        loop = "__device__ int f(int n) { return n > 1 ? n * f(n - 1) : 1; }\n" + SRC.replace("+= a;", "+= f(3);")
        with self.assertRaisesRegex(translate.Untranslatable, "calls itself"):
            translate.spec(loop, (), "add")

    PARTS = r'''
__device__ void split_in_two(float x, float& a, float& b) { a = x * 0.5f; b = a + 1.0f; }
extern "C" __global__ void leaves(const int* x, int* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    int v = x[i], r = 0;
    for (int k = 0; k < 6; ++k) {
        if (v % 5 == k) goto skip;
        for (int j = 0; j < 3; ++j) { r += v + j; if (r % 7 == 3) goto done; if (r % 11 == 5) goto skip; }
        r += 100;
    skip:
        r += 1;
    }
    r += 1000;
done:
    y[i] = r;
}
extern "C" __global__ void doubles(const double* a, const double* b, const double* c, double* f, int* k, unsigned int* u, long long* l, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    f[i] = __fma_rn(a[i], b[i], c[i]); k[i] = (int)c[i]; u[i] = (unsigned int)c[i]; l[i] = (long long)c[i];
}
using Far = long long;
typedef Far Farther;
extern "C" __global__ void other_names(int* y, const Far a, const Farther b, const int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = (int)(a - b) + i;
}
extern "C" __global__ void near_one(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = 1.0f - (float)expf(-(float)(x[i]));
}
extern "C" __global__ void pointers(float* a, float* b, float* const* table, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    float* both[2] = {a, b};
    both[i & 1][i] = i; table[0][i] = 2 * i; table[1][i] = 3 * i;
}
extern "C" __global__ void shared_halves(float* a, float* b, int n) {
    __shared__ float lo[256], hi[256];
    int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
    split_in_two((float)i, lo[t], hi[t]);
    __syncthreads();
    if (i < n) { a[i] = lo[255 - t]; b[i] = hi[255 - t]; }
}'''

    def _parts(self, name, *args):
        f = cp.RawModule(code=self.PARTS).get_function(name)
        f(((N + 255) // 256,), (256,), args)
        self.assertEqual((K.LAUNCHED[name, "metal"], K.LAUNCHED[name, "cpu"]), (1, 0), K.REASONS.get(name))

    def test_jumps(self):
        """a goto forward, out of one loop or two, or on to the next turn of one"""
        x, y = np.arange(N, dtype=np.int32) - 40, cp.zeros(N, np.int32)
        self._parts("leaves", cp.asarray(x), y, i4(N))

        def leaves(v):
            r = 0
            for k in range(6):
                skip = v - int(v / 5) * 5 == k                             # (C's %, which has the sign of v)
                for j in range(0 if skip else 3):
                    r += v + j
                    if r - int(r / 7) * 7 == 3:
                        return r
                    if r - int(r / 11) * 11 == 5:
                        skip = True
                        break
                r += 1 if skip else 101
            return r + 1000
        np.testing.assert_array_equal(y.get(), [leaves(int(v)) for v in x])

    def test_double_to_whole_and_fused(self):
        """a b + c rounded once, and a double cut to a whole number without going through a float"""
        from fractions import Fraction
        rng = np.random.default_rng(3)
        a, b = (rng.choice([-1, 1], N) * rng.uniform(1, 2, N) * 2.0 ** rng.integers(-20, 20, N) for _ in "ab")
        c = np.where(np.arange(N) % 2, -a * b * (1 + rng.integers(-3, 4, N) * 2.0 ** -52), rng.uniform(-3e9, 3e9, N))
        c[:4] = 16777217.9, -16777217.9, 2147483646.5, 4294967294.5
        f, k, u, l = cp.zeros(N, "f8"), cp.zeros(N, "i4"), cp.zeros(N, "u4"), cp.zeros(N, "i8")
        self._parts("doubles", cp.asarray(a), cp.asarray(b), cp.asarray(c), f, k, u, l, i4(N))
        np.testing.assert_array_equal(f.get(), [float(Fraction(p) * Fraction(q) + Fraction(r)) for p, q, r in zip(a.tolist(), b.tolist(), c.tolist())])
        whole = np.trunc(c)
        np.testing.assert_array_equal(k.get(), np.clip(whole, -2.0 ** 31, 2.0 ** 31 - 1))
        np.testing.assert_array_equal(u.get(), np.clip(whole, 0, 2.0 ** 32 - 1))
        fits = np.abs(whole) < 2.0 ** 62
        np.testing.assert_array_equal(l.get()[fits], whole[fits])

    def test_a_type_by_another_name(self):
        y = cp.zeros(N, "i4")
        self._parts("other_names", y, np.int64(2 ** 40 + 5), np.int64(2 ** 40), i4(N))
        np.testing.assert_array_equal(y.get(), np.arange(N) + 5)

    def test_comparisons_in_ptx(self):
        """MYNN's and Noah-MP's a > b and its like, in both spellings ArWen has"""
        rng = np.random.default_rng(6)
        a, b = rng.integers(-2, 3, N).astype(f4), rng.integers(-2, 3, N).astype(f4)
        a[:4], b[2:6] = np.nan, np.nan
        one = lambda op, reg, cut: ('asm("{ .reg .pred %s; setp.%s.f32 %s, %%1, %%2; selp.u32 %%0, 1, 0, %s%s; }" : "=r"(p) : "f"(a), "f"(b));'
                                    % (reg, op, reg, '"\n        "' if cut else "", reg))
        ops = dict(eq=np.equal, ne=np.not_equal, lt=np.less, le=np.less_equal, gt=np.greater, ge=np.greater_equal)
        code = "".join("__device__ unsigned int is_%s(float a, float b) { unsigned int p; %s return p; }\n" % (o, one(o, "%%q" if k % 2 else "p", k % 2))
                       for k, o in enumerate(ops))
        code += 'extern "C" __global__ void all(const float* a, const float* b, unsigned int* y, int n) { int i = threadIdx.x + blockIdx.x * blockDim.x; if (i < n) y[i] = '
        code += " | ".join(f"(is_{o}(a[i], b[i]) << {k})" for k, o in enumerate(ops)) + "; }"
        y = cp.zeros(N, "u4")
        f = cp.RawModule(code=code).get_function("all")
        f(((N + 63) // 64,), (64,), (cp.asarray(a), cp.asarray(b), y, i4(N)))
        self.assertIsNone(f._cpu)
        want = sum(op(a, b).astype("u4") << k for k, op in enumerate(ops.values()))
        want[np.isnan(a) | np.isnan(b)] = 0                          # (PTX's ne too, unlike C's !=)
        np.testing.assert_array_equal(y.get(), want)

    def test_tables_their_owner_fills(self):
        """Noah-MP's constants, which ArWen writes into the module after it is compiled: on the GPU with their values, also when they change"""
        m = cp.RawModule(code='__constant__ int d[2];\n__constant__ unsigned long long u;\n__constant__ float t[4];\n'
                              'extern "C" __global__ void read(float* y) { int i = threadIdx.x; float s = d[i & 1]; y[i] = t[i] + s + (float)(u >> 40); }')
        d, u, t = np.array([3, -70000], i4), np.array([5 << 40], "u8"), np.array([1, 2.5, -0.0, 1e-30], f4)
        for k in range(2):
            for n, v in (("d", d), ("u", u), ("t", t)):
                cp.ndarray(v.shape, dtype=v.dtype, memptr=m.get_global(n))[...] = cp.asarray(v)
            y = cp.zeros(4, f4)
            f = m.get_function("read")
            f(1, 4, (y,))
            np.testing.assert_array_equal(y.get(), t + np.tile(d.astype(f4), 2) + f4(u[0] >> 40))
            self.assertIsNone(f._cpu, K.REASONS.get("read"))
            t, u = t + 7, u * 3

    def test_tables_the_gpu_cannot_have(self):
        """values binary32 does not have, and a text that means its binary64: the processor's, and never the GPU's earlier values"""
        m = cp.RawModule(code='__constant__ float t[2];\nextern "C" __global__ void take(float* y) { y[threadIdx.x] = t[threadIdx.x]; }')
        t = cp.ndarray((2,), dtype=f4, memptr=m.get_global("t"))
        t[...] = cp.asarray(np.array([1, 2], f4))
        f, y = m.get_function("take"), cp.zeros(2, f4)
        for v in ([3, 4], [np.inf, 5], [6, 7]):
            t[...] = cp.asarray(np.array(v, f4))
            for _ in range(2):
                f(1, 2, (y,))
                np.testing.assert_array_equal(y.get(), np.array(v, f4))
        self.addCleanup(K.REFUSED.pop, "take", None)
        m = cp.RawModule(code='__constant__ double t[2];\nextern "C" __global__ void whole(float* y) { y[threadIdx.x] = (float)(t[threadIdx.x] - 1.0); }')
        cp.ndarray((2,), dtype="f8", memptr=m.get_global("t"))[...] = cp.asarray(np.array([1 + 2.0 ** -40, 3]))
        m.get_function("whole")(1, 2, (y,))
        np.testing.assert_array_equal(y.get(), np.array([2.0 ** -40, 2], f4))
        self.addCleanup(K.REFUSED.pop, "whole", None)

    def test_smallest_64_bit_word(self):
        """RUC's checks: the first column that failed, and what it had"""
        m = cp.RawModule(code='extern "C" __global__ void first(unsigned long long* w, const int* bad, int n) { int c = threadIdx.x + blockIdx.x * blockDim.x; '
                              'if (c < n && bad[c]) atomicMin(w + 1, ((unsigned long long)c << 32) | (unsigned int)bad[c]); }')
        f = m.get_function("first")
        for at, want in (([], None), ([4321], 4321), (range(777, N), 777), (range(N), 0)):
            bad = np.zeros(N, i4)
            bad[list(at)] = -9
            w = cp.full(3, 2 ** 64 - 1, "u8")
            f(((N + 63) // 64,), (64,), (w, cp.asarray(bad), i4(N)))
            got = [int(x) for x in w.get()]
            self.assertEqual((got[0], got[2]), (2 ** 64 - 1,) * 2)
            self.assertEqual(got[1], 2 ** 64 - 1 if want is None else want << 32 | (2 ** 32 - 9))
        self.assertIsNone(f._cpu, K.REASONS.get("first"))

    def test_references_to_device_memory(self):
        """RUC hands a helper float& arguments that are words of its slab, reached through pointers made in the kernel"""
        m = cp.RawModule(code='__device__ void both(float a, float& x, float& y) { x += a; y = x * 2; }\nextern "C" __global__ void refs(float* s, int n) {\n'
                              '  int i = threadIdx.x; float* p = s + n; float* q = p + n; if (i < n) { both(1.0f, s[i], q[i]); both(5.0f, p[i], q[i]); } }')
        y = cp.arange(12, dtype=f4)
        f = m.get_function("refs")
        f(1, 4, (y, i4(4)))
        np.testing.assert_array_equal(y.get(), [1, 2, 3, 4, 9, 10, 11, 12, 18, 20, 22, 24])
        self.assertIsNone(f._cpu, K.REASONS.get("refs"))

    def test_a_list_of_the_threads_own_arrays(self):
        """Noah-MP's radiation: const float *v[2] = { a, b } over local arrays"""
        m = cp.RawModule(code='extern "C" __global__ void own(float* y) { int i = threadIdx.x; float a[2] = { 1.0f * i, 2 }, b[2] = { 3, 4 };\n'
                              '  const float *v[2] = { a, b }; float s = 0; for (int k = 0; k < 2; ++k) s = s * 10 + v[k][0] + v[k][1]; y[i] = s; }')
        y = cp.zeros(3, f4)
        f = m.get_function("own")
        f(1, 3, (y,))
        np.testing.assert_array_equal(y.get(), [27, 37, 47])
        self.assertIsNone(f._cpu, K.REASONS.get("own"))

    def test_kernels_for_a_number_of_fields(self):
        names = ("sum<1>", "sum<3>")
        m = cp.RawModule(code="template<int N>\n__global__ void sum(const float* x, float* y) { float s = 0; for (int k = 0; k < N; ++k) { s += x[k]; } y[0] = s * N; }",
                         name_expressions=names)
        x, y = cp.arange(1, 5, dtype=f4), cp.zeros(2, f4)
        for k, n in enumerate(names):
            m.get_function(n)(1, 1, (x, y[k:]))
        np.testing.assert_array_equal(y.get(), [1, 18])

    def test_reductions(self):
        x = cp.asarray(np.array([[1, np.nan, 3], [0, 5, 6]], f4))
        wrong = cp.ReductionKernel("T x", "int32 y", "isfinite(x) ? 0 : 1", "a | b", "y = a", "0", "wrong")
        self.assertEqual((int(wrong(x)), int(wrong(x[1])), wrong(x, axis=1).get().tolist()), (1, 0, [1, 0]))

    def test_one_less_exp_of_next_to_nothing(self):
        """what P3 evaporates its last rain by: a digit lost in exp here was all of the answer"""
        x = (10.0 ** np.random.default_rng(4).uniform(-8, -1.3, N)).astype(f4)
        y = cp.zeros(N, f4)
        self._parts("near_one", cp.asarray(x), y, i4(N))
        off = np.abs(y.get() - (f4(1) - np.exp(-x.astype("f8")).astype(f4))) / f4(2.0 ** -24)
        self.assertLess((off > 0).mean(), 0.01)
        self.assertLessEqual(off.max(), 1)

    def test_p3_freezes_the_smallest_droplets(self):
        """a middle product under the smallest normal number is 0 on Apple's GPUs, and P3 froze no droplets of very cold cloud there"""
        text = """extern "C" __global__ void arht_freeze(const float* lamc, float* out, int n) {
            int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
            const float P3_CONS6 = 548.3114f, gam_q = 1.2164510e17f, tmp1 = 4.0e14f; float d = 1.0f / lamc[i], dum = (d * d) * d;
            out[i] = P3_CONS6 * gam_q * tmp1 * (dum * dum); }"""
        lamc = np.geomspace(1e5, 1.6e7, N).astype(f4)
        out = cp.zeros(N, f4)
        cp.RawModule(code=text).get_function("arht_freeze")((N // 64 + 1,), (64,), (cp.asarray(lamc), out, i4(N)))
        want = 548.3114 * 1.2164510e17 * 4.0e14 / lamc.astype("f8") ** 6
        self.assertLess(np.abs(out.get() / want - 1).max(), 3e-6)
        import re, gpuwm
        from pathlib import Path
        from arhtmodelviewer.metal import translate
        p3 = (Path(gpuwm.__file__).parent / "core/kernels/p3.cu").read_text()
        self.assertEqual(len(translate.SMALL[0][0].findall(re.sub(r"//[^\n]*", "", p3))), 1)     # (ArWen's own text still has it, once)

    def test_arrays_and_tables_of_pointers(self):
        a, b, c, d = (cp.zeros(N, f4) for _ in range(4))
        i = np.arange(N, dtype=f4)
        self._parts("pointers", a, b, cp.asarray(np.array([c.data.ptr, d.data.ptr], np.uint64)), i4(N))
        for got, want in ((a, np.where(i % 2, 0, i)), (b, np.where(i % 2, i, 0)), (c, 2 * i), (d, 3 * i)):
            np.testing.assert_array_equal(got.get(), want)

    def test_shared_memory_by_reference(self):
        a, b = cp.zeros(N, f4), cp.zeros(N, f4)
        self._parts("shared_halves", a, b, i4(N))
        i = np.arange(N) // 256 * 256 + 255 - np.arange(N) % 256
        np.testing.assert_array_equal(a.get(), i * f4(0.5))
        np.testing.assert_array_equal(b.get(), i * f4(0.5) + 1)

    def test_a_refusal_is_said_aloud(self):
        with self.assertLogs(K.log, "WARNING") as said:
            f = cp.RawModule(code='extern "C" __global__ void refused(float* y, int n) { again: y[0] += n; if (y[0] < 9) goto again; }').get_function("refused")
        self.assertIn("refused could not be made for this Mac's GPU", said.output[0])
        self.assertIn("refused", K.REFUSED)
        self.assertIsNone(f._pipe)

    def test_every_kernel_of_arwen_compiles(self):
        """All of ArWen's kernels, as read and with their switches' values in the text; tests/metal_refused.txt has the ones Metal never took (physics the
        viewer does not offer, for the most part).  A few minutes the first time, half a minute from then on."""
        import concurrent.futures
        from arhtmodelviewer.metal import cu2msl, translate
        from gpuwm.core import kernels as arwen
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "metal_refused.txt")) as f:
            known = {(u, k) for u, _, ks in (line.partition(":") for line in f if line[0] != "#") for k in ks.split()}
        jobs, refused, keep = [], {}, os.environ.get("GPUWM_BINARY32")
        os.environ["GPUWM_BINARY32"] = "all"                               # (as the viewer runs them)
        self.addCleanup(os.environ.__setitem__, "GPUWM_BINARY32", keep or "")

        def text(unit):
            try:
                s, o = arwen.module_source(unit), [str(x) for x in arwen.module_options(unit)]
                return [(unit, s, o, k) for k in cu2msl.Module(translate.source_for(s, o), o).kernels]
            except Exception as e:
                refused[unit, "*"] = str(e)
                return []

        def make(job):
            unit, s, o, k = job
            try:
                d = translate.spec(s, o, k)
                p = K.Pipeline(d["msl"], k, d["args"], d["sync"], d["dyn"], d["body"])
                if p.switches and k not in K.KEEP_ON_CPU:
                    msl = d["msl"]
                    for _, n in p.switches:
                        msl = msl.replace(f"int {n} = cc_a.{n};", f"constexpr int {n} = 1;")
                    K.compile_(msl, k, K.MATH)
            except Exception as e:
                refused[unit, k] = str(e)

        for unit in sorted(n[:-3] for n in os.listdir(os.path.dirname(arwen.__file__)) if n.endswith(".cu")):
            jobs += text(unit)
        with concurrent.futures.ThreadPoolExecutor(6) as pool:
            list(pool.map(make, jobs))
        for job in jobs:                                                   # alone: one that crashes Apple's compiler service takes its neighbours with it
            if (job[0], job[3]) not in known and refused.pop((job[0], job[3]), None):
                make(job)
        self.assertGreater(len(jobs), 1500)
        self.last_refused = refused
        new = {k: v[:300] for k, v in refused.items() if k not in known}
        self.assertEqual(new, {}, "refused now, and so on the processor")


if __name__ == "__main__":
    unittest.main()
