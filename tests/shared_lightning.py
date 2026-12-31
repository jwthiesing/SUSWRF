"""Shared lightning (flashes.py) and siren stations with two players: a host page and a friend's page, the friend coming
in under another host name (friend.test, sent to 127.0.0.1 by the browser), so the server and the page both treat it as
another computer with a join code.  Run from the patch folder, on the GPU:

  python -m tests.shared_lightning --make --src RUN_FOLDER --root SCRATCH     a small recording from a real one, once
  python -m tests.shared_lightning --endpoint --root SCRATCH                  the host's answers alone, no browser
  python -m tests.shared_lightning --pages --root SCRATCH --out DIR           the two pages (tests/shared_lightning.cjs)

--make copies the full snapshots of T0..T1 and multiplies their recorded flash rates by --scale (default 8: a recorded
storm has about one flash in 4 s, too few to count in a short test).  The snapshots also get a made-up tornado warning (WARN) whose west side cuts
through Shawnee, so some of the town's sirens sound and some do not.  SRC is only read.  Nothing goes to the internet."""
import argparse, http.client, json, pathlib, subprocess, sys, threading, time, urllib.parse

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np
from arhtmodelviewer import chaserec, flashes, server

FRIEND = 'friend.test'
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
            return self._json({'roads': [[4, 1, [i * M, y0, i * M, y1]] for i in xs] + [[4, 1, [x0, j * M, x1, j * M]] for j in ys],
                               'pending': 0, 'busy': False})
        if path.startswith(NET): return self._error(404, 'offline test')
        return super().do_GET()
    def do_POST(self):
        if self.path.startswith(NET): return self._error(404, 'offline test')
        return super().do_POST()


TOWN = ('Shawnee', 58.1, 19.0)          # km on the recording's map
WARN = dict(id=9001, code='TOR', kind='TOR', tags=[], storm=1, t0=3400.0, t1=5200.0, active=True, hazard='Tornado. Synthetic, for the test',
            poly=[[57.6, 8.0], [82.0, 8.0], [82.0, 36.0], [57.6, 36.0]])


def make(src, dst, scale, t0, t1):
    s, d = pathlib.Path(src) / 'chase', pathlib.Path(dst) / 'chase'
    d.mkdir(parents=True, exist_ok=True)
    (d / 'meta.json').write_bytes((s / 'meta.json').read_bytes())
    n = 0
    for p in sorted(s.glob('s*.npz')):
        if not t0 <= int(p.stem[1:]) / 10 <= t1: continue
        with np.load(p) as z: a = {k: z[k] for k in z.files}
        lt = chaserec._unjs(a['lightning'])
        for c in lt['cells']: c[2] *= scale
        lt['total'] *= scale
        a['lightning'] = chaserec._js(lt); n += 1
        if 'state' in a:
            st = chaserec._unjs(a['state']); st['warnings'] = (st.get('warnings') or []) + [WARN]; a['state'] = chaserec._js(st)
        np.savez_compressed(d / p.name, **a)
    print(f'{n} snapshots, flash rates x {scale}: {dst}')


class Http:
    def __init__(self, port, host=None, token=None): self.port, self.host, self.token = port, host, token
    def __call__(self, path, body=None):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=20)
        h = {'Content-Type': 'application/json'}
        if self.host: h['Host'] = f'{self.host}:{self.port}'
        if self.token: h['X-Chase-Token'] = self.token
        c.request('POST' if body is not None else 'GET', path, json.dumps(body) if body is not None else None, h)
        r = c.getresponse(); b = r.read(); c.close()
        try: return r.status, json.loads(b)
        except ValueError: return r.status, None


def storm(rp):
    c = rp.flash_source()['cells']
    return float((c[:, 0] * c[:, 2]).sum() / c[:, 2].sum()), float((c[:, 1] * c[:, 2]).sum() / c[:, 2].sum())


def endpoint(port, rp):
    me = Http(port); ok = []
    def check(name, good, what=''): ok.append(bool(good)); print('PASS' if good else 'FAIL', name, what, flush=True)
    code = me('/api/c/host', {'on': True})[1]['code']
    st, d = Http(port, FRIEND)('/api/cities?lat0=35&lon0=-97&minpop=500'); check('towns refused without a token', st == 403, st)
    tok = Http(port, FRIEND)('/api/c/join', {'name': 'f', 'kind': 'suv', 'color': [1, 1, 1], 'code': code})[1]['token']
    fr = Http(port, FRIEND, tok)
    st, d = fr('/api/cities?lat0=35&lon0=-97&minpop=500'); check('towns read with a token', st == 200 and len(d) > 100, (st, len(d or [])))
    st, _ = Http(port, FRIEND)('/api/c/lightning?x0=0&y0=0&x1=1&y1=1&feed=1'); check('lightning refused without a token', st == 403, st)
    rp.control(paused=False, speed=1, seek=(rp.t0 + rp.t1) / 2)
    cx, cy = storm(rp)
    def ask(who, x, y):
        st, d = who(f'/api/c/lightning?x0={x-80:.2f}&y0={y-80:.2f}&x1={x+80:.2f}&y1={y+80:.2f}&feed=1')
        assert st == 200, (st, d)
        return d
    got, lead, ms, eps = ({}, {}), [], [], set()
    def run(k, who, x, y, secs, every):
        end = time.monotonic() + secs
        while time.monotonic() < end:
            w = time.perf_counter(); d = ask(who, x, y); ms.append((time.perf_counter() - w) * 1000); eps.add(d['ep'])
            for e in d['flashes']:
                if e[0] in got[k]: assert got[k][e[0]] == e, 'a flash changed between polls'
                else: got[k][e[0]] = e; lead.append(e[1] - d['now'])
            time.sleep(every)
    T = [threading.Thread(target=run, args=(0, me, cx - 3, cy, 16, 2)), threading.Thread(target=run, args=(1, fr, cx + 4, cy + 3, 16, 1.3))]
    [t.start() for t in T]; [t.join() for t in T]
    a, b = got; both = a.keys() & b.keys()
    late = [e[1] for g in got for e in g.values()]
    one = [i for i in a.keys() ^ b.keys() if min(late) + 3 < (a.get(i) or b.get(i))[1] < max(late) - 5
           and all(abs(v) < 70 for v in ((a.get(i) or b.get(i))[2] / 1000 - cx, (a.get(i) or b.get(i))[3] / 1000 - cy))]
    air = [i for i in both if a[i][10]]
    check('both asked and got the same flashes', len(both) > 10 and not one and all(a[i] == b[i] for i in both), f'{len(both)} shared, {len(one)} seen by one, {len(air)} with a channel in the air')
    check('one stretch throughout', len(eps) == 1, eps)
    first = sorted(lead)
    print(f'  answers {np.median(ms):.0f} ms median, {max(ms):.0f} max; first heard of {first[len(first) // 10]:.2f} s ahead (10th percentile)')
    kinds = {k: sum(1 for i in both if a[i][9] == k) for k in (0, 1, 2)}
    crawl = sum(1 for i in air if a[i][10]['crawl'])
    print(f'  levels {kinds}, crawlers {crawl}, bolts {len(air) - crawl}, to ground {sum(a[i][6] for i in both)}')
    n1 = sum(1 for i in both if a[i][7] < 1) / (max(late) - min(late)); r = ask(me, cx, cy)['total']
    print(f'  shown at the default intensity {n1:.2f}/s, the recording\'s rate {r:.2f}/s')
    ep = ask(me, cx, cy)['ep']; rp.control(seek=rp.t0 + 60); d = ask(fr, cx, cy)
    check('a seek starts afresh', d['ep'] == ep + 1 and not {e[0] for e in d['flashes']} & (a.keys() | b.keys()))
    n = ask(me, cx, cy)
    check('and both agree at once', [e for e in n['flashes'] if e[0] in {q[0] for q in d['flashes']}] == d['flashes'])
    me('/api/c/host', {'on': False})
    return 0 if all(ok) else 1


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('make', 'endpoint', 'pages'): ap.add_argument('--' + k, action='store_true')
    ap.add_argument('--src'); ap.add_argument('--root', required=True); ap.add_argument('--out')
    ap.add_argument('--scale', type=float, default=8); ap.add_argument('--t0', type=float, default=2900); ap.add_argument('--t1', type=float, default=3850)
    ap.add_argument('--port', type=int, default=8890); ap.add_argument('--timeout', type=float, default=280)
    ap.add_argument('--only', default='', help='the page steps to run, comma separated (all: empty)')
    ap.add_argument('--browser', default='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' if sys.platform == 'darwin' else 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')
    a = ap.parse_args(); run = pathlib.Path(a.root).resolve() / 'run'
    if a.make: make(a.src, run, a.scale, a.t0, a.t1)
    if not (a.endpoint or a.pages): sys.exit(0)
    server._players.start()
    srv = server._Server(('127.0.0.1', a.port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    rp = server.APP.replay = chaserec.Replay(run)
    rc = 0
    try:
        if a.endpoint: rc = endpoint(a.port, rp)
        if a.pages:
            out = pathlib.Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
            rp.control(paused=False, speed=1, seek=3500); cx, cy = storm(rp)
            opt = dict(port=a.port, out=str(out), browser=a.browser, storm=[cx * 1000, cy * 1000], friend=FRIEND, town=[TOWN[1] * 1000, TOWN[2] * 1000], warnT0=WARN['t0'], only=a.only, profiles=str(out / 'profiles'))
            p = subprocess.Popen(['node', str(HERE / 'shared_lightning.cjs'), json.dumps(opt)])
            try: rc = p.wait(timeout=a.timeout) or rc
            except subprocess.TimeoutExpired:
                p.terminate() if sys.platform != 'win32' else subprocess.run(['taskkill', '/T', '/F', '/PID', str(p.pid)], capture_output=True); rc = 124; print('TIMEOUT', flush=True)
    finally:
        srv.shutdown(); srv.server_close(); server._players.close()
    sys.exit(rc)
