"""The accuracy check of the Mac's GPU (metal/check.py, verify.py, record.py) on small kernels of its own: that it finds wrong results, and only
those.  The check itself, on a storm: python -m arhtmodelviewer.metal.check (docs/METAL.md); with real kernels made wrong: ... --fault KERNEL:FIELD:skip"""
import logging, os, sys, tempfile, time, unittest
from pathlib import Path
if sys.platform != "darwin":
    raise unittest.SkipTest("for a Mac")
os.environ["GPUWM_BINARY32"] = ""
os.environ["ARHTMODELVIEWER_BACKEND"] = "metal"
import arhtmodelviewer
import cupy as cp
import numpy as np
from arhtmodelviewer.metal import check, kernels as K, record, verify

SRC = r'''
#define I (blockIdx.x*blockDim.x+threadIdx.x)
extern "C" __global__ void two(const float* x, float* big, float* small, int* kind, int n) { int i = I; if (i >= n) return;
    big[i] = 1.0e5f + x[i]; small[i] = 1.0e-6f * x[i]; kind[i] = x[i] > 0.5f ? 1 : 0; }
extern "C" __global__ void level(const float* x, float* soil, int n) { int i = I; if (i < n) soil[i] = i < n / 4 ? 1.0e-6f * x[i] : x[i]; }
extern "C" __global__ void cut(const float* x, float* y, int n) { int i = I; if (i < n) { float v = expf(x[i]) * powf(x[i], 0.37f); y[i] = v > 1.5f ? v * 1000.0f : 0.0f; } }
'''
N = 4096
f4, i4 = np.float32, np.int32


class Wrong(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.old = record.CACHE, record._PARTS
        record.CACHE = Path(self.tmp.name)
        self.forget()
        self.x = cp.asarray(np.random.default_rng(5).random(N, f4))
        self.addCleanup(self.back)
        logging.getLogger("arhtmodelviewer.metal.kernels").setLevel(logging.CRITICAL)
        self.addCleanup(logging.getLogger("arhtmodelviewer.metal.kernels").setLevel, logging.NOTSET)

    def forget(self):
        record._FAILED, K._RECORD = None, None
        K.UNCHECKED.clear()

    def back(self):
        record.CACHE, record._PARTS = self.old
        K.CHECKER, K.CHECK_NEW = None, False
        self.forget()

    def args(self, name, start=0.0):
        full = lambda t=f4: cp.full(N, start, t)
        return {"two": lambda: (self.x, full(), full(), full(i4), i4(N)), "level": lambda: (self.x, full().reshape(4, -1), i4(N)), "cut": lambda: (self.x * 2, full(), i4(N))}[name]()

    def both(self, name, fault=None, args=None):
        with check.faults({name: fault} if fault else {}):
            f = cp.RawModule(code=SRC).get_function(name)
        self.assertIsNotNone(f._pipe, K.REASONS.get(name))
        return verify.both(f, (N // 256, 1, 1), (256, 1, 1), args or self.args(name), 0)

    def test_right_kernels_pass(self):
        for name in ("two", "level", "cut"):
            r = self.both(name)
            self.assertIsNone(verify.verdict(r), name)
        self.assertEqual(set(self.both("two")["fields"]), {"big", "small", "kind"})

    def test_a_small_field_is_not_lost_in_a_large_one(self):
        r = self.both("two", ("small", "scale"))
        self.assertTrue(verify.verdict(r).startswith("small: "), verify.verdict(r))
        self.assertIsNone(r["fields"]["big"])
        self.assertIn("whole numbers", verify.verdict(self.both("two", ("kind", "skip"))))

    def test_a_small_level_is_not_lost_in_its_field(self):
        a, b = np.ones((4, 8), f4), np.ones((4, 8), f4)
        a[1], b[1] = 1e-7, 0
        e = verify.errors(a, b, np.zeros_like(a))
        self.assertLess(e["peak"], 1e-6)
        self.assertEqual(e["slab"], 1.0)
        self.assertTrue(verify.over(e))

    def test_subnormals_are_zero(self):
        a, b = np.ones((4, 8), f4), np.ones((4, 8), f4)
        a[1], b[1], a[2, 0] = 1e-39, 0, 0
        b[2, 0] = 1e-40
        self.assertIsNone(verify.errors(a, b, np.zeros_like(a)))
        a[1] = 1e-30                                                        # (1e-30 of the field's largest: next to nothing)
        self.assertFalse(verify.over(verify.errors(a, b, np.zeros_like(a))))

    def test_a_missing_store(self):
        self.assertIn("big: ", verify.verdict(self.both("two", ("big", "skip"))))
        # what it would have stored is there already: only the disturbed second look can tell
        a = self.args("two")
        self.both("two", args=a)
        self.assertIsNone(verify.verdict(self.both("two", args=a)))
        r = self.both("two", ("small", "skip"), a)
        self.assertTrue(r["fields"]["small"]["probe"])
        self.assertTrue(verify.verdict(r).startswith("small: "))

    def test_a_view_of_more_than_its_shape(self):
        whole = cp.zeros(N, f4)
        f = lambda: (self.x, whole[:N // 4], i4(N))
        self.assertIsNone(verify.verdict(self.both("level", args=f())))
        self.assertIn("soil (past its shape)", verify.verdict(self.both("level", ("soil", "scale"), f())))

    def test_many_arrays_in_one_block_are_copied_once(self):
        """A copy from each address to the block's end filled a 64 GB Mac (the land models' work space, December 2026)."""
        whole = cp.zeros(8 * N, f4)
        a = (self.x, whole[N:2 * N], whole[5 * N:6 * N], whole[3 * N:4 * N].view(i4), i4(N))
        with check.faults({}):
            f = cp.RawModule(code=SRC).get_function("two")
        side = verify.Side(f, (N // 256, 1, 1), (256, 1, 1), a)
        self.assertLessEqual(sum(r.size for r in side.save().values()), whole.nbytes + self.x.nbytes + 65536)
        # and every byte of it is compared once: the arrays, and what lies between them
        at = lambda fd: fd[1] + fd[6]
        spans = sorted({(at(fd), at(fd) + verify._span(fd)) for fd in side.fields})
        self.assertTrue(all(one[1] <= two[0] for one, two in zip(spans, spans[1:])), spans)
        first = verify.address(a[1])
        self.assertGreaterEqual(sum(e - b for b, e in spans if b >= first and e <= first + 7 * N * 4), 7 * N * 4)
        r = self.both("two", args=a)
        self.assertIsNone(verify.verdict(r))
        self.assertLessEqual({"big", "small", "kind"}, set(r["fields"]))
        for fault in ("big", "small", "kind"):
            self.assertIn(fault + ": ", verify.verdict(self.both("two", (fault, "skip"), (self.x, *(cp.zeros_like(q) for q in a[1:4]), i4(N)))))
            whole[...] = 0
            self.assertIn(fault + ": ", verify.verdict(self.both("two", (fault, "skip"), a)))

    def test_nan_always_counts(self):
        a = np.ones(100, f4)
        b = a.copy(); b[3] = np.nan
        self.assertTrue(verify.over(verify.errors(a, b, a * 0)))
        self.assertIsNone(verify.errors(b, b.copy(), a))

    def test_rounding_at_a_threshold_is_no_fault(self):
        # inputs whose value lands on the threshold: the two sides' expf and powf, a last place apart, fall on both sides of it
        v = np.linspace(0.5, 1.5, 1 << 20, dtype=f4)
        near = v[np.argsort(np.abs(np.exp(v.astype(float)) * v.astype(float) ** 0.37 - 1.5))[:N]]
        self.x = cp.asarray(near / 2)
        r = self.both("cut")
        e = r["fields"]["y"]
        self.assertGreater(e["raw"]["peak"], 0.9)                           # (0 against 1500)
        self.assertGreater(e["sensitive"], 0)
        self.assertIsNone(verify.verdict(r))
        self.assertIsNotNone(verify.verdict(self.both("cut", ("y", "skip"))))

    def test_a_failure_moves_the_kernel_to_the_processor(self):
        failed = {}
        c = K.CHECKER = check.Checker(failed)
        with check.faults({"two": ("small", "skip")}):
            f = cp.RawModule(code=SRC).get_function("two")
            a = self.args("two")
            f((N // 256,), (256,), a)
        self.assertEqual((list(failed), c.kernels["two"]["status"]), (["two"], "failed"))
        want = 1.0e-6 * self.x.get()
        np.testing.assert_allclose(a[2].get(), want, rtol=1e-5)             # (the processor's result is what stays)
        a = self.args("two")
        before = K.LAUNCHED["two", "cpu"]
        f((N // 256,), (256,), a)
        self.assertEqual(K.LAUNCHED["two", "cpu"], before + 1)
        np.testing.assert_allclose(a[2].get(), want, rtol=1e-5)
        # and in the next process, from the record
        K.CHECKER = None
        self.assertIsNotNone(record.why_due())
        record.save(dict(kernels=c.kernels, failed=failed))
        self.forget()
        self.assertIsNone(record.why_due())
        m = cp.RawModule(code=SRC)
        self.assertIsNone(m.get_function("two")._pipe)
        self.assertIn("wrong", K.REASONS["two"])
        self.assertIsNotNone(m.get_function("cut")._pipe)

    def test_a_new_macos_makes_it_due_and_keeps_the_list(self):
        record.save(dict(kernels={"two": dict(status="failed")}, failed={"two": "x"}))
        record._PARTS = dict(record.parts(), macos="99Z99")
        self.forget()
        self.assertIn("macOS", record.why_due())
        self.assertEqual(record.failed(), {"two": "x"})
        record.save(dict(kernels={"two": dict(status="ok")}, failed={}))
        self.assertIsNone(record.why_due())
        self.assertEqual(record.failed(), {})

    def test_a_check_that_cannot_finish_is_not_tried_for_ever(self):
        record.begun()                                         # (no result ever comes: also what a frozen Mac leaves)
        self.assertIsNotNone(record.why_due())
        record.begun()
        record.put_off()                                       # (Ctrl+C: does not count)
        self.assertIsNotNone(record.why_due())
        record.begun()
        self.assertIsNone(record.why_due())
        old = time.time() - record.REST - 60
        os.utime(record.path(), (old, old))
        self.assertIsNotNone(record.why_due())

    def test_a_kernel_never_checked(self):
        record.save(dict(kernels={"two": dict(status="ok")}, failed={}))
        self.forget()
        logging.getLogger("arhtmodelviewer.metal.kernels").setLevel(logging.NOTSET)
        with self.assertLogs("arhtmodelviewer.metal.kernels", "WARNING") as seen:
            for name in ("two", "cut", "cut"):
                cp.RawModule(code=SRC).get_function(name)((N // 256,), (256,), self.args(name))
        self.assertEqual(len(seen.output), 1)
        self.assertIn("cut runs on the GPU and has not been checked", seen.output[0])

    def test_live(self):
        record.save(dict(kernels={}, failed={}))
        self.forget()
        K.CHECK_NEW = True
        with check.faults({"two": ("small", "skip")}):
            m = cp.RawModule(code=SRC)
            for name in ("two", "cut", "cut"):
                a = self.args(name)
                m.get_function(name)((N // 256,), (256,), a)
        d = record.load()
        self.assertEqual({k: v["status"] for k, v in d["kernels"].items()}, {"two": "failed", "cut": "ok"})
        self.assertIsNone(m.get_function("two")._pipe)
        self.assertIsNotNone(m.get_function("cut")._pipe)

    def test_faults_reach_the_store(self):
        t = "kernel void k(x)\n{ float p = a[i]; if (a[b[i]] == 1) a[b[i]] = p; c.a[0] = 2; a[1] += p; }"
        self.assertEqual(check.broken(t, "a", "skip"), "kernel void k(x)\n{ float p = a[i]; if (a[b[i]] == 1) (void)( p); c.a[0] = 2; (void)( p); }")
        self.assertIn("a[1] += ( p) * 1.01f;", check.broken(t, "a", "scale"))
        with self.assertRaises(ValueError):
            check.broken(t, "b", "skip")


if __name__ == "__main__":
    unittest.main()
