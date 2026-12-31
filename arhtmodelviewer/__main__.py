"""python -m arhtmodelviewer serve [port] [--no-browser] [--lan]

--lan lets other computers poll the radars (GR2Analyst), not use the page.

The server runs as a child process under a small supervisor.  A GPU fault
(CUDA "illegal memory access" and the like) poisons the whole process -- every
later GPU call fails the same way -- so the child exits with RESTART_CODE and
the supervisor starts a fresh one on the same port.  On a Mac's GPU (backend
"metal") the fresh one runs the model on the processor, also when the GPU took
the whole process down: the next start tries the GPU again."""
import os
import signal
import subprocess
import sys
import threading
import time

RESTART_CODE = 75
CRASHED = {-getattr(signal, s) for s in ("SIGABRT", "SIGBUS", "SIGFPE", "SIGILL", "SIGSEGV", "SIGTRAP") if hasattr(signal, s)}
UPDATE_CODE = 76          # (sim.UPDATE_CODE) the page asked for the new code: restarted on it


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "serve":
        argv = argv[1:]
    port = 8830
    nums = [a for a in argv if a.isdigit()]
    if nums:
        port = int(nums[0])
    open_browser = "--no-browser" not in argv
    lan = "--lan" in argv
    if "--child" in argv or "--no-supervisor" in argv:
        from .server import serve
        serve(port, open_browser=open_browser and "--child" not in argv, lan=lan)
        return
    # --chase (Chase-Test.cmd): the browser opens chase mode instead of the viewer
    supervise(port, open_browser, lan, "/chase" if "--chase" in argv else "/")


def supervise(port: int, open_browser: bool, lan: bool = False, page: str = "/") -> None:
    cmd = [sys.executable, "-m", "arhtmodelviewer", "serve", str(port), "--no-browser", "--child"] + (["--lan"] if lan else [])
    env = dict(os.environ, ARHTMODELVIEWER_SUPERVISED="1", ARHTMODELVIEWER_PARENT=str(os.getpid()))
    first = True
    while True:
        if first and open_browser:
            import webbrowser
            threading.Timer(2.5, lambda: webbrowser.open(f"http://127.0.0.1:{port}{page}")).start()
        first = False
        proc = subprocess.Popen(cmd, env=env)
        try:
            code = proc.wait()
        except KeyboardInterrupt:                 # (it got the Ctrl+C too, and saves the run: up to 30 s)
            try:
                proc.wait(timeout=35)
                return
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            return
        if code == UPDATE_CODE:
            print("Atmos-WRF was updated; restarting on the new code (your browser page reloads by itself)...",
                  flush=True)
            time.sleep(0.5)
            continue
        if env.get("ARHTMODELVIEWER_BACKEND") == "metal" and (code == RESTART_CODE or code in CRASHED):
            env.update(ARHTMODELVIEWER_BACKEND="cpu", ARHTMODELVIEWER_GPU_FAILED="1")
            print("The model stopped on this Mac's GPU. Restarting Atmos-WRF with the model on the processor, which is slower (your "
                  "browser page reconnects by itself). The next start uses the GPU again.", flush=True)
            time.sleep(1.0)
            continue
        if code != RESTART_CODE:
            sys.exit(code)
        print("The GPU engine hit an error; restarting Atmos-WRF (your browser page reconnects by itself)...",
              flush=True)
        time.sleep(1.0)


if __name__ == "__main__":
    main()
