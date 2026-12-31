"""Temporal clouds in real chase sessions: the real /chase page in headless Edge (D3D11), driven over CDP by
tests/temporal_sessions.cjs.  Run from the patch folder, on the GPU:

  python tests/temporal_sessions.py --scenario replay --run 20261219-211534 --out DIR [--root BUILD]
  scenarios: replay, mp (host + 2 joined clients), life (settings / resize / GL objects), slow (Temporal clouds when slow, on the test drive), endure (--minutes 8)

The server is the patch's own Handler on 127.0.0.1 only.  Requests that would go to the internet (map tiles, OSM roads
and buildings, observations) are answered here: a synthetic one-mile road grid, 404 for the rest.  --root: the patch
copy to test (its arhtmodelviewer, web and output/runs)."""
import argparse, json, os, pathlib, subprocess, sys, threading, urllib.parse

HERE = pathlib.Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--scenario', required=True)
ap.add_argument('--run', default='20261219-211534')
ap.add_argument('--root', default=str(HERE.parent))
ap.add_argument('--port', type=int, default=8860)
ap.add_argument('--out', required=True)
ap.add_argument('--temporal', default='balanced')
ap.add_argument('--minutes', type=float, default=8)
ap.add_argument('--timeout', type=float, default=150)
ap.add_argument('--browser', default='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' if sys.platform == 'darwin' else 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')
a = ap.parse_args()
sys.path.insert(0, str(pathlib.Path(a.root).resolve()))
from arhtmodelviewer import server, chaserec
assert pathlib.Path(server.__file__).resolve().parents[1] == pathlib.Path(a.root).resolve(), server.__file__

NET = ('/tiles/', '/api/tiles', '/api/volume/ground', '/api/volume/landcover', '/api/volume/buildings', '/api/volume/fuel',
       '/api/metar', '/api/hrrr', '/api/c/tunnel', '/api/synoptic', '/api/library', '/api/survey')


class Handler(server.Handler):
    def log_message(self, *x): pass
    def do_GET(self):
        path = self.path.split('?')[0]
        if path == '/api/volume/roads':
            q = dict(urllib.parse.parse_qsl(self.path.partition('?')[2]))
            x0, y0, x1, y1 = (float(q[k]) for k in ('x0', 'y0', 'x1', 'y1'))
            M = 1.609344
            xs = range(int(x0 // M), int(x1 // M) + 2); ys = range(int(y0 // M), int(y1 // M) + 2)
            r = [[4, 1, [i * M, y0, i * M, y1]] for i in xs] + [[4, 1, [x0, j * M, x1, j * M]] for j in ys]
            return self._json({'roads': r, 'pending': 0, 'busy': False})
        if path.startswith(NET): return self._error(404, 'offline test')
        return super().do_GET()
    def do_POST(self):
        if self.path.startswith(NET): return self._error(404, 'offline test')
        return super().do_POST()


if __name__ == '__main__':
    server._players.start()
    srv = server._Server(('127.0.0.1', a.port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    if a.scenario != 'slow':                         # (slow: the test drive, no recording needed)
        server.APP.replay = chaserec.Replay(pathlib.Path(a.root) / 'output' / 'runs' / a.run)
    out = pathlib.Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    opt = dict(scenario=a.scenario, port=a.port, out=str(out), run=a.run, temporal=a.temporal, minutes=a.minutes, browser=a.browser,
               profiles=str(out.parent / 'profiles'))
    p = subprocess.Popen(['node', str(HERE / 'temporal_sessions.cjs'), json.dumps(opt)])
    try: rc = p.wait(timeout=a.timeout)
    except subprocess.TimeoutExpired:
        p.terminate() if sys.platform != 'win32' else subprocess.run(['taskkill', '/T', '/F', '/PID', str(p.pid)], capture_output=True); rc = 124; print('TIMEOUT', flush=True)
    srv.shutdown(); srv.server_close(); server._players.close()
    sys.exit(rc)
