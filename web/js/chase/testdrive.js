'use strict';
// Chase mode's test drive (3.3.2-test): with no run loaded, chase mode drives under a made-up supercell
// (testdrive-storm.js) instead of saying "No run", so the graphics can be tried without running the model.
// It sits between chase mode and the server: while no run is loaded, the model's answers (the run's state, the cloud
// volume, the air at the car, the lightning, the tornadoes) are made here from the storm, and everything else (the
// roads, buildings, gas stations and the ground's picture, which the server gives for its test-drive map with no
// run: server.py _test_drive; multiplayer; the map tiles) still comes from the server.  A real run, once one is
// loaded, takes over at the next poll.  Off with ?testdrive=0 in the address; ?td=<s> starts the storm's clock
// there.  The tornado (Settings, "Test storm tornado"): down a minute after the start and on the ground from then on
// (the default), or one every 45 minutes, on the ground for 15 (?td=400: just before the first).
const TestDrive = (() => {
  const realFetch = window.fetch.bind(window);
  const off = new URLSearchParams(location.search).get('testdrive') === '0';
  const st = { on: false, info: null, infoBusy: null, start: 0, speed: 1, tPause: null, worker: null, seq: 0, jobs: new Map(),
               runId: 'testdrive-' + Date.now().toString(36) };
  // the storm's model time (s): it starts as the page does, in real time (the run-speed cap scales it)
  // (?td=<s> in the address starts the storm's clock there: ?td=400, two minutes before the first tornado)
  const T0 = Math.max(0, +new URLSearchParams(location.search).get('td') || 0), EPOCH = Date.UTC(2026, 4, 21, 22, 5);           // 21 May, 22:05Z (5:05 pm CDT): a low, warm sun
  let tBase = T0, tAt = performance.now();
  const now = () => tBase + (performance.now() - tAt) / 1000 * st.speed;
  function setSpeed(s) { tBase = now(); tAt = performance.now(); st.speed = Math.max(0, Math.min(10, s)); }

  // Settings, "Test storm tornado" (game.js VIS0 tdTor): 'always' or 'cycle'
  // (/chase?scene=snow or fire, wild.js: no tornado and no warnings over them)
  // (the fire's: no storm either, its smoke stands in a clear sky; &storm=1 keeps it)
  const wild = /[?&]scene=(snow|fire)\b/.test(location.search), clear = /[?&]scene=fire\b/.test(location.search) && !/[?&]storm=1\b/.test(location.search);
  const mode = () => { if (wild) { TDStorm.setMode('cycle'); return 'cycle'; } const m = window.Chase && Chase.st && Chase.st.vis && Chase.st.vis.tdTor; TDStorm.setMode(m); return TDStorm.mode; };
  const json = (d, status = 200) => new Response(JSON.stringify(d), { status, headers: { 'Content-Type': 'application/json' } });
  const nope = (msg = 'no run', status = 404) => json({ error: msg }, status);

  async function info() {
    if (st.info) return st.info;
    if (!st.infoBusy) st.infoBusy = realFetch('/api/c/testdrive').then(r => (r.ok ? r.json() : null)).catch(() => null);
    st.info = await st.infoBusy; st.infoBusy = null;
    return st.info;
  }

  // ---------------------------------------------------------------- what the model would say
  function warnings(t) {
    const out = [], S = TDStorm, F = S.F, R = S.R;
    if (wild) return out;
    const quad = (c, back, ahead, w0, w1) => [
      [c[0] - F[0] * back - R[0] * w0, c[1] - F[1] * back - R[1] * w0], [c[0] - F[0] * back + R[0] * w0, c[1] - F[1] * back + R[1] * w0],
      [c[0] + F[0] * ahead + R[0] * w1, c[1] + F[1] * ahead + R[1] * w1], [c[0] + F[0] * ahead - R[0] * w1, c[1] + F[1] * ahead - R[1] * w1]];
    // a severe thunderstorm warning, issued again every 40 minutes along the storm's path
    const ti = Math.floor(t / 2400) * 2400;
    out.push({ id: `td-svr-${ti}`, code: 'SVR', kind: 'SVR', tags: [], storm: 1, t0: ti, t1: ti + 2700, active: true,
               hazard: '70 mph wind gusts and golf ball size hail', poly: quad(S.centre(ti), 10, 45, 14, 24) });
    // the tornado on the ground all the time: a tornado warning issued again every 30 minutes along its path
    if (mode() === 'always') {
      const tw = Math.floor(t / 1800) * 1800;
      out.push({ id: `td-tor-a-${tw}`, code: 'TOR', kind: 'TOR', tags: [], storm: 1, t0: tw, t1: tw + 2100, active: true,
                 hazard: 'Tornado. Radar indicated rotation', poly: quad(S.centre(tw), 5, 30, 6, 12) });
      return out;
    }
    // a tornado warning from two minutes before each tornado until ten minutes after it lifts
    const ts = S.torStart(t);
    for (const t0 of [ts.now, ts.next]) {
      const a = t0 - 120, b = t0 + 900 + 600;
      if (t < a || t > b) continue;
      out.push({ id: `td-tor-${t0}`, code: 'TOR', kind: 'TOR', tags: [], storm: 1, t0: a, t1: b, active: true,
                 hazard: 'Tornado. Radar indicated rotation', poly: quad(S.centre(a), 5, 26, 6, 11) });
    }
    return out;
  }
  async function state() {
    mode();
    const d = await info(), t = now(), c = TDStorm.centre(t), tor = TDStorm.tornado(t);
    const map = { lat0: d ? d.lat0 : 35.33, lon0: d ? d.lon0 : -97.62 };
    return {
      run_id: st.runId, status: 'running', testdrive: true, t, model_ms: EPOCH + t * 1000, speed: st.speed,
      realtime: null, settings: { map, speed_limit: st.speed }, proj: d ? d.proj : null,
      warnings: warnings(t), radars: radars(d), drylines: [],
      tracks: clear ? [] : [{ id: 1, x: c[0] * 1000, y: c[1] * 1000, vx: TDStorm.V[0], vy: TDStorm.V[1], w: 45, ended: null }],
      tornado_tracks: tor ? [torTrack(t, tor)] : [],
    };
  }
  const efOf = w => (w < 38 ? 0 : w < 49 ? 1 : w < 61 ? 2 : w < 74 ? 3 : w < 89 ? 4 : 5);
  // the tornado's track as the server sends it, with its history (the Storm data page's tornado graph: max wind and
  // p' along the track): a point every 20 s of storm time since it touched down (the last hour of it), in the
  // server's full point format [t, x m, y m, EF, wind m/s, vrot, cc, width m, p' hPa, resolved].  TDStorm.tornado(t)
  // is a pure function of t, so the past points are rebuilt exactly; kept in st.torHist and added to as time goes
  // on (started again for a new tornado, a new touchdown or the clock going back)
  function torPt(t, tor) {
    // width: the core's diameter (testdrive-storm.js wind3's radius of the strongest wind, ~450 m for the wedge)
    const rm1 = 55 + 65 * Math.max(0, Math.min(1, (tor.wind - 30) / 42)), rm0 = rm1 + (450 - rm1) * (tor.wedge || 0);
    // p': the cyclostrophic estimate of the core's pressure drop, -rho V^2 (rho ~1.1 kg/m3), in hPa
    const pp = Math.round(-1.1 * tor.wind * tor.wind / 100 * 10) / 10;
    return [t, tor.x * 1000, tor.y * 1000, efOf(tor.wind), tor.wind, null, null, Math.round(2 * rm0), pp, 1];
  }
  function torTrack(t, tor) {
    const t0 = t - tor.age, EVERY = 20, KEEP = 3600;
    let h = st.torHist;
    if (!h || h.id !== tor.id || Math.abs(h.t0 - t0) > 1 || t < h.last) h = st.torHist = { id: tor.id, t0, pts: [], last: -Infinity };
    for (let k = Math.max(Math.ceil((h.last - h.t0) / EVERY + 1e-6), Math.ceil((t - KEEP - h.t0) / EVERY), 0); h.t0 + k * EVERY <= t; k++) {
      const tk = h.t0 + k * EVERY, p = TDStorm.tornado(tk);
      if (p && p.id === tor.id) h.pts.push(torPt(tk, p));
      h.last = tk;
    }
    while (h.pts.length && h.pts[0][0] < t - KEEP) h.pts.shift();
    const pts = h.pts.concat(t > h.last ? [torPt(t, tor)] : []);
    let ef = 0, wind = 0;
    for (const p of pts) { ef = Math.max(ef, p[3]); wind = Math.max(wind, p[4]); }
    return { id: tor.id, active: true, ef, wind, t0: pts.length ? pts[0][0] : t, t1: t, pts };
  }
  function targets() {
    mode();
    const tor = TDStorm.tornado(now());
    return { tornadoes: tor ? [{ id: tor.id, x: tor.x * 1000, y: tor.y * 1000, wind: tor.wind }] : [], patches: [] };
  }
  // a job for the storm's worker (the cloud volume, a radar frame, a radar sweep): its answer as the server's
  function job(msg, t) {
    if (!st.worker) {
      st.worker = new Worker('/static/js/chase/testdrive-storm.js');
      st.worker.onmessage = e => { const j = st.jobs.get(e.data.id); if (j) { st.jobs.delete(e.data.id); j(e.data); } };
    }
    const id = ++st.seq;
    return new Promise(res => {
      st.jobs.set(id, d => res(d.err ? nope(d.err, 500)
        : new Response(d.buf, { status: 200, headers: { 'Content-Type': 'application/octet-stream', 'X-Model-Time': String(t) } })));
      st.worker.postMessage({ id, t, ...msg, opts: { mode: mode(), ...(msg.opts || {}) } });
    });
  }
  function blank(b) {                                 // no cloud in the box
    const n = 4, head = new TextEncoder().encode(JSON.stringify({ field: 'cloud', units: 'log10 g/kg', nx: n, ny: n, nz: n, box: b.map(v => v * 1000),
      ztop: 18000, scale: 40, offset: 121, channels: 2, ground: false, insets: [], t: now(), testdrive: true })), buf = new Uint8Array(4 + head.length + 2 * n * n * n);
    new DataView(buf.buffer).setUint32(0, head.length, true); buf.set(head, 4);
    return new Response(buf.buffer, { status: 200, headers: { 'Content-Type': 'application/octet-stream', 'X-Model-Time': String(now()) } });
  }
  function volume(q) {
    const box = ['x0', 'y0', 'x1', 'y1'].map(k => parseFloat(q.get(k)));
    if (box.some(v => !Number.isFinite(v))) return Promise.resolve(nope('x0, y0, x1, y1 (km) needed', 400));
    if (q.get('far')) return Promise.resolve(nope('no storm patch in that box'));     // all of it is in the box
    if (clear) return Promise.resolve(blank(box));
    return job({ kind: 'volume', box }, now());
  }

  // ---------------------------------------------------------------- the radar (the minimap's)
  // one radar, KTLX (Twin Lakes, at Norman), where the real one is; a frame every 2 minutes of the storm's time, the
  // last 30 minutes of them for the minimap's loop (they are made from the storm at their own time)
  const FRAME_S = 120, SITE = { icao: 'KTLX', lat: 35.333, lon: -97.278 };
  function radars(d) {
    if (!d || !d.proj) return [];
    if (!st.site) {
      const p = d.proj, rad = Math.PI / 180, lat = SITE.lat * rad;
      const rho = p.R * p.F / Math.pow(Math.tan(Math.PI / 4 + lat / 2), p.n), th = p.n * (SITE.lon - p.lon0) * rad;
      st.site = { icao: SITE.icao, name: 'Twin Lakes (Norman, OK)', lat: SITE.lat, lon: SITE.lon, x: rho * Math.sin(th), y: p.rho0 - rho * Math.cos(th) };
    }
    return [st.site];
  }
  function frames() {
    if (clear) return json([]);
    const K = Math.floor(now() / FRAME_S), out = [];
    for (let k = 0; k <= K; k++) out.push({ i: k, t: k * FRAME_S, epoch_ms: EPOCH + k * FRAME_S * 1000, radars: st.site ? [SITE.icao] : [] });
    return json(out);
  }
  function frame(q) {
    const i = parseInt(q.get('i'), 10), product = q.get('product');
    if (!['cref', 'ref1km', 'reflow'].includes(product)) return Promise.resolve(nope(`${product}: not in the test drive (reflectivity only)`));
    if (!Number.isFinite(i) || i < 0) return Promise.resolve(nope('no such frame'));
    return job({ kind: 'frame', opts: { product } }, i * FRAME_S);
  }
  function ppi(q) {
    const i = parseInt(q.get('i'), 10), moment = q.get('moment');
    if (!st.site || q.get('icao') !== SITE.icao) return Promise.resolve(nope('no such radar'));
    if (!['REF', 'VEL', 'SRV'].includes(moment)) return Promise.resolve(nope(`${moment}: not in the test drive (REF, VEL, SRV)`));
    if (!Number.isFinite(i) || i < 0) return Promise.resolve(nope('no such frame'));
    return job({ kind: 'ppi', opts: { rx: st.site.x / 1000, ry: st.site.y / 1000, moment } }, i * FRAME_S);
  }
  function air(q) {
    mode();
    const t = now(), pts = (q.get('p') || '0,0').split(';').map(s => s.split(',').map(Number));
    return json({ t, air: pts.map(p => ({ ...TDStorm.air(p[0] / 1000, p[1] / 1000, t), inside: true })), dryline: null });
  }
  function lightning() {
    if (clear) return json({ t: now(), cells: [], total: 0, half: true });
    const cells = TDStorm.lightning(now());
    return json({ t: now(), cells, total: cells.reduce((s, c) => s + c[2], 0), half: true });
  }

  // the run's state: a real run, when one is loaded, always wins; the test drive's once the server says there is none.
  // A failed answer says neither: the test drive goes on if it was on, else the page gets the failure (one failed poll
  // put a chase in progress under the test storm, and its score back to 0)
  async function stateAnswer(input, init) {
    let r = null, d = null, err = null;
    try { r = await realFetch(input, init); if (r.ok) d = await r.clone().json(); } catch (e) { err = e; }
    if (!d) {
      if (st.on) return json(await state());
      if (err) throw err;
      return r;
    }
    st.decided = true;
    if (d.run_id && d.status !== 'none') { if (st.on) console.info('chase: a run is loaded, the test drive is over'); st.on = false; return r; }
    if (!st.on) { st.on = true; console.info('chase: no run loaded, test drive under the built-in storm'); }
    return json(await state());
  }

  // ---------------------------------------------------------------- between chase mode and the server
  window.fetch = async (input, init) => {
    if (off) return realFetch(input, init);
    const url = new URL(typeof input === 'string' ? input : input.url, location.href);
    if (url.origin !== location.origin || !url.pathname.startsWith('/api/')) return realFetch(input, init);
    const path = url.pathname, q = url.searchParams;
    // (the first targets poll goes out just before the first state poll: nothing yet, rather than the server's "no run")
    if (path === '/api/pmw/targets' && !st.decided) return json({ tornadoes: [], patches: [] });
    if (path === '/api/state') return stateAnswer(input, init);
    if (!st.on) return realFetch(input, init);
    switch (path) {
      case '/api/pmw/targets': return json(targets());
      case '/api/volume': return volume(q);
      case '/api/volume/times': return json({ times: [], ms0: EPOCH, every: 0 });
      case '/api/c/air': return air(q);
      // (the server's library sounding's numbers with no run loaded; x, y kept for a run loaded since the last poll)
      case '/api/c/env': q.set('testdrive', '1'); return realFetch('/api/c/env?' + q);
      case '/api/c/lightning': return lightning();
      case '/api/c/damage': return nope();
      case '/api/c/wild': return wild ? realFetch(input, init) : nope();          // (no snow or fire without its scene)
      case '/api/frames': return frames();
      case '/api/frame': return frame(q);
      case '/api/ppi': return ppi(q);
      case '/api/run/speed': {
        try { const b = JSON.parse(init && init.body || '{}'); if (Number.isFinite(+b.limit)) setSpeed(+b.limit > 0 ? +b.limit : 4); } catch (e) { /* bad body */ }
        return json({ ok: true });
      }
      case '/api/run/realtime': setSpeed(1); return json({ ok: true });
      default: return realFetch(input, init);
    }
  };
  return { get on() { return st.on; }, now, setSpeed };
})();
