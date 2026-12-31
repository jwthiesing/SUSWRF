"""A Mac's GPU that fails: the server comes back with the model on the processor (__main__.supervise), and the memory number (chaseperf.py)."""
import json
import os
import signal
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from arhtmodelviewer import __main__ as main
from arhtmodelviewer import chaseperf, sim


class Supervisor(unittest.TestCase):
    def run_with(self, backend, codes):
        """(the backend of each server that was started, the exit code) when they end with ``codes``."""
        seen, codes = [], list(codes)

        def popen(cmd, env):
            seen.append(env.get("ARHTMODELVIEWER_BACKEND"))
            return mock.Mock(wait=mock.Mock(return_value=codes.pop(0)))
        with mock.patch.dict(os.environ, ARHTMODELVIEWER_BACKEND=backend), mock.patch.object(main.subprocess, "Popen", popen), \
                mock.patch.object(main.time, "sleep"), mock.patch("builtins.print"), self.assertRaises(SystemExit) as end:
            main.supervise(8830, False)
        return seen, end.exception.code

    def test_a_gpu_error_goes_to_the_processor(self):
        self.assertEqual(self.run_with("metal", [main.RESTART_CODE, 0]), (["metal", "cpu"], 0))

    def test_so_does_a_crash(self):
        for s in (signal.SIGSEGV, signal.SIGABRT, signal.SIGBUS):
            self.assertEqual(self.run_with("metal", [-s, 0]), (["metal", "cpu"], 0))

    def test_an_update_keeps_the_processor(self):
        self.assertEqual(self.run_with("metal", [main.RESTART_CODE, main.UPDATE_CODE, 0]), (["metal", "cpu", "cpu"], 0))

    def test_a_port_in_use_or_a_stop_does_not(self):
        for code in (1, -signal.SIGTERM, -signal.SIGKILL):
            self.assertEqual(self.run_with("metal", [code]), (["metal"], code))

    def test_other_backends_as_before(self):
        self.assertEqual(self.run_with("cuda", [main.RESTART_CODE, 0]), (["cuda", "cuda"], 0))
        for b in ("cuda", "cpu"):
            self.assertEqual(self.run_with(b, [-signal.SIGSEGV]), ([b], -signal.SIGSEGV))


class Run(unittest.TestCase):
    def test_metal_errors_are_gpu_faults(self):
        from arhtmodelviewer.metal.rt import MetalError
        self.assertTrue(sim.gpu_fault(MetalError("the GPU gave up on a batch of kernels: Insufficient Memory")))
        self.assertFalse(sim.gpu_fault(ValueError("no")))

    def test_the_page_is_told(self):
        from arhtmodelviewer.metal.rt import MetalError
        with tempfile.TemporaryDirectory() as d, mock.patch.object(sim, "GPU_FAULT_FILE", Path(d) / "e.json"), \
                mock.patch.dict(os.environ, ARHTMODELVIEWER_SUPERVISED="1"), mock.patch.object(sim.threading, "Timer") as timer:
            run = mock.Mock(run_id="r", error="", engine=mock.Mock(t=60.0))
            sim.restart_after_gpu_fault(run, MetalError("gone"))
            self.assertIn("on the processor", run.error)
            self.assertEqual(timer.call_args.kwargs["args"], (main.RESTART_CODE,))
            self.assertEqual(json.loads((Path(d) / "e.json").read_text())["error"], "gone")
            from arhtmodelviewer import server
            for failed, said in (("1", True), ("", False)):
                with mock.patch.dict(os.environ, ARHTMODELVIEWER_GPU_FAILED=failed):
                    self.assertEqual("on the processor until the next start" in server._gpu_notice()["notice"], said)


@unittest.skipUnless(sys.platform == "darwin", "a Mac's GPU")
class Memory(unittest.TestCase):
    def test_a_number(self):
        s = chaseperf.Stats()
        s.gpu()
        self.assertRegex(s.vram, r"^\d+\.\d/\d+ GiB$")
        with mock.patch("subprocess.check_output", side_effect=OSError):
            s.gpu()
        self.assertEqual(s.vram, "n/a")


if __name__ == "__main__":
    unittest.main()
